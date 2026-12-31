//! Shared-weight concurrent MTP speculative decoding (`B = 1..=4`) for [`Mistral5BatchWorker`].
//!
//! - For `B = 1` survivors inside the batch loop (e.g. after a concurrent peer completes): runs
//!   the full concurrent `GDP||MoE + DSA||MoE` solo verify path (`slot_forward_spec`) at `d = 3`.
//! - For `B = 2..=4`: drafts per-slot prefixes with `slot_mtp_draft` (or reuses prefetched drafts
//!   from the previous fused `commit_spec_and_mtp_draft`), verifies ALL `B * L` tokens in ONE
//!   shared-weight Metal 4 pass (`forward_batch_mtp_step`), applies exact per-row greedy or
//!   Leviathan sampled verification + `think_guard`, and commits+prefetches each slot!

use std::time::Instant;

use oxil_models::{
    M5AdaptiveMtp, M5DecodeGrammar, M5SlotCheckpoint, Mistral5BatchSlotGuard, Mistral5Model,
    ModelError, TekkenTokenizer, filter_m5_grammar_token,
};

use crate::mistral5_batch::{ActiveBatchStream, M5StreamEvent, finish_active_stream};

/// Per-stream MTP prefetch + adaptive depth governor state carried inside [`ActiveBatchStream`].
#[derive(Debug)]
pub(crate) struct M5BatchMtpState {
    pub(crate) prefetched_drafts: Option<Vec<u32>>,
    pub(crate) gov: M5AdaptiveMtp,
    pub(crate) prev_commit_ms: f64,
}

impl M5BatchMtpState {
    #[must_use]
    pub(crate) fn new(max_depth: usize) -> Self {
        Self {
            prefetched_drafts: None,
            gov: M5AdaptiveMtp::new(max_depth),
            prev_commit_ms: 0.0,
        }
    }

    pub(crate) fn clear_prefetch(&mut self) {
        self.prefetched_drafts = None;
        self.prev_commit_ms = 0.0;
    }
}

/// Returns `true` when every active stream (`1 <= B <= 2`) has synced MTP state (`mtp_kv_pos + 1 == kv_pos`)
/// and at least one stream can benefit from speculative verification (`max_rem >= 2`).
///
/// For `B >= 3`, Mistral 5's 512-expert `top_k = 10` MoE already saturates expert-weight bandwidth
/// at `L = 1` with 0% speculative rejection waste, so `B >= 3` stays on pure `L = 1` batching.
pub(crate) fn can_run_batch_mtp(model: &Mistral5Model, active: &[ActiveBatchStream]) -> bool {
    let b = active.len();
    if !model.mtp_enabled() || b == 0 || b > 2 || model.config.mtp_depth == 0 {
        return false;
    }
    let any_multi = active
        .iter()
        .any(|st| st.job.max_tokens.saturating_sub(st.generated_count) >= 2);
    if !any_multi {
        return false;
    }
    active.iter().all(|st| {
        matches!(
            (st.slot.kv_pos(), st.slot.mtp_kv_pos()),
            (Ok(kv), Ok(mtp)) if kv > 0 && mtp.saturating_add(1) == kv
        )
    })
}

/// Target speculative draft depth for a concurrent batch of `batch_len` (`1..=2`) streams:
/// - `B = 1` (survivor): `depth = min(3, mtp_depth)` (`L = 4`, full concurrent `GDP||MoE + MTP`!)
/// - `B = 2`: `depth = min(1, mtp_depth)` (`L = 2`, `total_T = 4` -> hits fused `lm_head_argmax`
///   and `gemv_t4` with half the unique experts of `L = 4`, while keeping both streams MTP-synced!)
#[must_use]
pub(crate) fn batch_mtp_target_depth(batch_len: usize, model_depth: usize) -> usize {
    let cap = if batch_len <= 1 { 3 } else { 1 };
    model_depth.min(cap)
}

/// Outcome of verifying one stream's `drafts` against its `[L]` verify outputs.
#[derive(Debug, PartialEq, Eq)]
struct RowVerifyOutcome {
    accepted_in_verify: usize,
    accepted_drafts: usize,
    emitted: Vec<u32>,
    next_tok: u32,
    stopped: bool,
}

fn verify_row_tokens<S>(
    st: &mut ActiveBatchStream<S>,
    tok: Option<&TekkenTokenizer>,
    drafts: &[u32],
    row_argmax: &[u32],
    row_logits: Option<&[f32]>,
    vocab: usize,
    eos: u32,
) -> RowVerifyOutcome {
    let is_sampled = st.job.sample.temperature > 0.0;
    let g_active = tok.is_some()
        && st
            .job
            .lazy_grammar
            .as_deref()
            .is_some_and(M5DecodeGrammar::is_active);
    let mut accepted_in_verify = 1usize;
    let mut accepted_drafts = 0usize;
    let mut emitted = Vec::with_capacity(drafts.len() + 1);
    let mut stopped = false;
    let mut next_tok = eos;
    let mut matched_all = true;
    let mut lazy_triggered_mid = false;
    let mut gen_count = st.generated_count;

    for (i, &cand) in drafts.iter().enumerate() {
        if let Some(close_tok) = st.think_guard.force_close_if_needed(cand, gen_count) {
            next_tok = close_tok;
            matched_all = false;
            break;
        }
        let row = row_logits.and_then(|lg| lg.get(i * vocab..(i + 1) * vocab));
        if g_active
            && let Some(t) = tok
            && !st
                .job
                .lazy_grammar
                .as_deref()
                .is_none_or(|g| g.accepts_token(t, cand))
        {
            let rem = st.job.max_tokens.saturating_sub(gen_count);
            next_tok = if let (Some(g), Some(r)) = (st.job.lazy_grammar.as_deref_mut(), row) {
                g.select_next_token(t, r, st.job.sample, &mut st.rng, rem)
            } else {
                eos
            };
            matched_all = false;
            break;
        }
        let accepted = if is_sampled && let Some(r) = row {
            match Mistral5Model::verify_batch_sampled_draft(r, cand, st.job.sample, &mut st.rng) {
                Ok(()) => Ok(()),
                Err(corr) => Err(corr),
            }
        } else {
            let tgt = row_argmax.get(i).copied().unwrap_or(eos);
            if tgt == cand { Ok(()) } else { Err(tgt) }
        };

        match accepted {
            Ok(()) => {
                accepted_drafts += 1;
                st.think_guard.observe(cand);
                emitted.push(cand);
                gen_count += 1;
                if cand == eos || gen_count >= st.job.max_tokens {
                    accepted_in_verify += 1;
                    stopped = true;
                    matched_all = false;
                    break;
                }
                if let Some(t) = tok
                    && let Some(g) = st.job.lazy_grammar.as_deref_mut()
                {
                    if g_active {
                        g.advance_active(t, cand);
                    } else {
                        g.observe_unconstrained(t, cand);
                        if g.is_active() {
                            // Commit strictly before `cand` and feed `cand` on next step with CPU logits.
                            next_tok = cand;
                            lazy_triggered_mid = true;
                            matched_all = false;
                            break;
                        }
                    }
                }
                accepted_in_verify += 1;
            }
            Err(corr) => {
                let rem = st.job.max_tokens.saturating_sub(gen_count);
                next_tok = if g_active && let Some(t) = tok {
                    filter_m5_grammar_token(
                        st.job.lazy_grammar.as_deref_mut(),
                        t,
                        corr,
                        row,
                        st.job.sample,
                        &mut st.rng,
                        rem,
                    )
                } else {
                    corr
                };
                matched_all = false;
                break;
            }
        }
    }

    if matched_all {
        let last_i = drafts.len();
        let last_row = row_logits.and_then(|lg| lg.get(last_i * vocab..(last_i + 1) * vocab));
        let raw_next = if is_sampled && let Some(r) = last_row {
            Mistral5Model::sample_batch_row(
                row_argmax.get(last_i).copied().unwrap_or(eos),
                Some(r),
                st.job.sample,
                &mut st.rng,
            )
        } else {
            row_argmax.get(last_i).copied().unwrap_or(eos)
        };
        next_tok = if g_active && let Some(t) = tok {
            let rem = st.job.max_tokens.saturating_sub(gen_count);
            filter_m5_grammar_token(
                st.job.lazy_grammar.as_deref_mut(),
                t,
                raw_next,
                last_row,
                st.job.sample,
                &mut st.rng,
                rem,
            )
        } else {
            raw_next
        };
    }

    if !stopped && !lazy_triggered_mid {
        next_tok = st.think_guard.filter_and_observe(next_tok, gen_count);
        if !g_active
            && let Some(t) = tok
            && let Some(g) = st.job.lazy_grammar.as_deref_mut()
        {
            g.observe_unconstrained(t, next_tok);
        }
        emitted.push(next_tok);
        gen_count += 1;
        if next_tok == eos || gen_count >= st.job.max_tokens {
            stopped = true;
        }
    }

    RowVerifyOutcome {
        accepted_in_verify,
        accepted_drafts,
        emitted,
        next_tok,
        stopped,
    }
}

fn run_solo_l1_sync_mtp_step<F>(
    model: &Mistral5Model,
    active: &mut Vec<ActiveBatchStream>,
    logits_buf: &mut Vec<f32>,
    vocab: usize,
    eos: u32,
    on_finish: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(Mistral5BatchSlotGuard, Vec<u32>, Vec<(usize, [u8; 32])>, Option<M5SlotCheckpoint>),
{
    let st = &mut active[0];
    st.stats.mtp_used = true;
    let is_sampled = st.job.sample.temperature > 0.0;
    let g_active = st
        .job
        .lazy_grammar
        .as_deref()
        .is_some_and(M5DecodeGrammar::is_active);
    let need_logits = is_sampled || g_active;
    let t_vf = Instant::now();
    let argmax = model.slot_forward_l1_sync_mtp(
        st.slot.slot_id(),
        st.next_input_token,
        need_logits,
        logits_buf,
    )?;
    let l1_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
    st.stats.verify_steps += 1;
    st.stats.verify_ms += l1_ms;
    st.mtp.gov.observe(0, 0, 0, l1_ms);
    st.mtp.prev_commit_ms = 0.0;

    let raw_next = if is_sampled {
        Mistral5Model::sample_batch_row(argmax, logits_buf.get(..vocab), st.job.sample, &mut st.rng)
    } else {
        argmax
    };
    let guarded = st
        .think_guard
        .filter_and_observe(raw_next, st.generated_count);
    let rem = st.job.max_tokens.saturating_sub(st.generated_count);
    let next_tok = filter_m5_grammar_token(
        st.job.lazy_grammar.as_deref_mut(),
        &model.tokenizer,
        guarded,
        need_logits.then(|| logits_buf.get(..vocab)).flatten(),
        st.job.sample,
        &mut st.rng,
        rem,
    );
    st.generated_count += 1;
    st.stats.completion_tokens = st.generated_count;
    let send_ok = st.job.event_tx.send(M5StreamEvent::Token(next_tok)).is_ok();
    let stopped = !send_ok
        || st.job.cancel.is_cancelled()
        || next_tok == eos
        || st.generated_count >= st.job.max_tokens;
    if stopped {
        let finished = active.remove(0);
        finish_active_stream(finished, on_finish);
    } else {
        st.next_input_token = next_tok;
    }
    Ok(())
}

/// Runs ONE lockstep shared-weight speculative MTP step for `B = 1..=4` active streams.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_batch_mtp_step<F>(
    model: &Mistral5Model,
    active: &mut Vec<ActiveBatchStream>,
    logits_buf: &mut Vec<f32>,
    vocab: usize,
    eos: u32,
    on_finish: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(Mistral5BatchSlotGuard, Vec<u32>, Vec<(usize, [u8; 32])>, Option<M5SlotCheckpoint>),
{
    let b = active.len();
    // Solo survivor fast non-speculative `L = 1` path when adaptive MTP selects `d = 0`.
    if b == 1 && active[0].mtp.prefetched_drafts.is_none() {
        let rem = active[0]
            .job
            .max_tokens
            .saturating_sub(active[0].generated_count);
        if active[0].mtp.gov.next_depth(rem) == 0 {
            return run_solo_l1_sync_mtp_step(model, active, logits_buf, vocab, eos, on_finish);
        }
    }

    let target_d = batch_mtp_target_depth(b, model.config.mtp_depth);
    let mut row_drafts: Vec<Vec<u32>> = Vec::with_capacity(b);
    let mut row_draft_ms: Vec<f64> = Vec::with_capacity(b);
    let mut max_d = 0usize;

    for st in active.iter_mut() {
        st.stats.mtp_used = true;
        let rem = st.job.max_tokens.saturating_sub(st.generated_count);
        let want_d = if b == 1 {
            usize::try_from(st.mtp.gov.next_depth(rem)).unwrap_or(0)
        } else {
            target_d.min(rem.saturating_sub(1))
        };
        let mut draft_ms = 0.0f64;
        let drafts = if want_d == 0 {
            st.mtp.clear_prefetch();
            Vec::new()
        } else if let Some(mut pf) = st.mtp.prefetched_drafts.take() {
            if pf.len() > want_d {
                pf.truncate(want_d);
            }
            pf
        } else {
            let t_dr = Instant::now();
            let dr = model.slot_mtp_draft(
                st.slot.slot_id(),
                st.next_input_token,
                u32::try_from(want_d).unwrap_or(3),
            )?;
            draft_ms = t_dr.elapsed().as_secs_f64() * 1000.0;
            st.stats.draft_ms += draft_ms;
            dr
        };
        st.stats.draft_proposed += drafts.len();
        max_d = max_d.max(drafts.len());
        row_drafts.push(drafts);
        row_draft_ms.push(draft_ms);
    }

    let verify_len = max_d + 1;
    let any_need_logits = active.iter().any(|st| {
        st.job.sample.temperature > 0.0
            || st
                .job
                .lazy_grammar
                .as_deref()
                .is_some_and(M5DecodeGrammar::is_active)
    });
    let slot_ids: Vec<u32> = active.iter().map(|st| st.slot.slot_id()).collect();
    let mut packed_toks = Vec::with_capacity(b * verify_len);
    for (r, st) in active.iter().enumerate() {
        packed_toks.push(st.next_input_token);
        packed_toks.extend_from_slice(&row_drafts[r]);
        while packed_toks.len() < (r + 1) * verify_len {
            packed_toks.push(st.next_input_token);
        }
    }

    let t_vf = Instant::now();
    let argmax_all = if b == 1 {
        model.slot_forward_spec(slot_ids[0], &packed_toks, any_need_logits, logits_buf)?
    } else {
        model.forward_batch_mtp_step(
            &slot_ids,
            &packed_toks,
            verify_len,
            any_need_logits,
            logits_buf,
        )?
    };
    let vf_ms = t_vf.elapsed().as_secs_f64() * 1000.0;

    let mut outcomes: Vec<RowVerifyOutcome> = Vec::with_capacity(b);
    let mut survivors = 0usize;
    for (r, st) in active.iter_mut().enumerate() {
        let a_slice = argmax_all
            .get(r * verify_len..(r + 1) * verify_len)
            .unwrap_or(&[]);
        let row_wants_logits = st.job.sample.temperature > 0.0
            || st
                .job
                .lazy_grammar
                .as_deref()
                .is_some_and(M5DecodeGrammar::is_active);
        let lg_slice = if any_need_logits && row_wants_logits {
            logits_buf.get(r * verify_len * vocab..(r + 1) * verify_len * vocab)
        } else {
            None
        };
        let mut out = verify_row_tokens(
            st,
            Some(&model.tokenizer),
            &row_drafts[r],
            a_slice,
            lg_slice,
            vocab,
            eos,
        );
        st.stats.verify_steps += 1;
        st.stats.verify_ms += vf_ms;
        st.stats.draft_accepted += out.accepted_drafts;
        if b == 1 {
            let used_d = u32::try_from(row_drafts[r].len()).unwrap_or(0);
            st.mtp.gov.observe(
                used_d,
                row_drafts[r].len(),
                out.accepted_drafts,
                row_draft_ms[r] + vf_ms + st.mtp.prev_commit_ms,
            );
        }

        let mut send_ok = true;
        for &tok in &out.emitted {
            st.generated_count += 1;
            st.stats.completion_tokens = st.generated_count;
            if st.job.event_tx.send(M5StreamEvent::Token(tok)).is_err() {
                send_ok = false;
                break;
            }
        }
        if !send_ok || st.job.cancel.is_cancelled() {
            out.stopped = true;
        }
        if !out.stopped {
            survivors += 1;
        }
        outcomes.push(out);
    }

    let next_target_d = batch_mtp_target_depth(survivors.max(1), model.config.mtp_depth);
    let mut i = 0usize;
    let mut r = 0usize;
    while i < active.len() {
        let out = &outcomes[r];
        let accepted_slice = &packed_toks[r * verify_len..r * verify_len + out.accepted_in_verify];
        let slot_id = active[i].slot.slot_id();
        r += 1;

        let t_cm = Instant::now();
        if out.stopped {
            model.slot_commit_spec(slot_id, accepted_slice)?;
            active[i].stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            active[i].mtp.clear_prefetch();
            let finished = active.remove(i);
            finish_active_stream(finished, on_finish);
        } else {
            let rem_after = active[i]
                .job
                .max_tokens
                .saturating_sub(active[i].generated_count);
            let next_d = if survivors <= 1 {
                usize::try_from(active[i].mtp.gov.next_depth(rem_after)).unwrap_or(0)
            } else {
                next_target_d.min(rem_after.saturating_sub(1))
            };
            if next_d > 0 {
                let pf = model.slot_commit_spec_and_mtp_draft(
                    slot_id,
                    accepted_slice,
                    out.next_tok,
                    u32::try_from(next_d).unwrap_or(3),
                )?;
                let cm_ms = t_cm.elapsed().as_secs_f64() * 1000.0;
                active[i].mtp.prefetched_drafts = Some(pf);
                active[i].mtp.prev_commit_ms = cm_ms;
                active[i].stats.commit_ms += cm_ms;
            } else {
                model.slot_commit_spec(slot_id, accepted_slice)?;
                active[i].mtp.clear_prefetch();
                active[i].stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            }
            active[i].next_input_token = out.next_tok;
            i += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_models::{
        M5PrefillReport, M5ThinkBudgetGuard, Mistral5DecodeStats, Mistral5SampleParams, SplitMix64,
    };
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use crate::mistral5_batch::M5BatchJob;
    use crate::mistral5_routes::M5PreparedPrompt;

    fn mk_dummy_stream(sample: Mistral5SampleParams, max_tokens: usize) -> ActiveBatchStream<u32> {
        let (event_tx, _rx) = mpsc::unbounded_channel();
        ActiveBatchStream {
            slot: 1,
            job: M5BatchJob {
                prepared: M5PreparedPrompt {
                    prompt_ids: vec![1, 2],
                    img_token_id: 10,
                    mm_embeds_bf16: Vec::new(),
                    media_spans: Vec::new(),
                },
                max_tokens,
                sample,
                constraint: None,
                lazy_grammar: None,
                cancel: CancellationToken::new(),
                event_tx,
            },
            next_input_token: 10,
            rng: SplitMix64::new(7),
            think_guard: M5ThinkBudgetGuard::with_enabled(34, 35, 2, max_tokens, true),
            generated_count: 1,
            stats: Mistral5DecodeStats::default(),
            prefill: M5PrefillReport::default(),
            prefill_checkpoint: None,
            mtp: M5BatchMtpState::new(3),
            decode_start: Instant::now(),
        }
    }

    #[test]
    fn verify_row_handles_full_accept_partial_reject_and_rem_one() {
        let greedy = Mistral5SampleParams::default();
        // 1. All 3 drafts match -> 4 tokens emitted, accepted_in_verify = 4!
        let mut s_full = mk_dummy_stream(greedy, 16);
        let out_full = verify_row_tokens(&mut s_full, None, &[5, 6, 7], &[5, 6, 7, 8], None, 16, 2);
        assert_eq!(out_full.accepted_in_verify, 4);
        assert_eq!(out_full.accepted_drafts, 3);
        assert_eq!(out_full.emitted, vec![5, 6, 7, 8]);
        assert_eq!(out_full.next_tok, 8);
        assert!(!out_full.stopped);

        // 2. Draft 0 matches, draft 1 mismatches -> 2 tokens emitted (5, 9), accepted_in_verify = 2!
        let mut s_part = mk_dummy_stream(greedy, 16);
        let out_part = verify_row_tokens(&mut s_part, None, &[5, 6, 7], &[5, 9, 7, 8], None, 16, 2);
        assert_eq!(out_part.accepted_in_verify, 2);
        assert_eq!(out_part.accepted_drafts, 1);
        assert_eq!(out_part.emitted, vec![5, 9]);
        assert_eq!(out_part.next_tok, 9);
        assert!(!out_part.stopped);

        // 3. Remaining budget == 1 (empty drafts, padded verify row) -> emits row 0, stops cleanly!
        let mut s_rem1 = mk_dummy_stream(greedy, 2);
        let out_rem1 = verify_row_tokens(&mut s_rem1, None, &[], &[11, 12, 13, 14], None, 16, 2);
        assert_eq!(out_rem1.accepted_in_verify, 1);
        assert_eq!(out_rem1.accepted_drafts, 0);
        assert_eq!(out_rem1.emitted, vec![11]);
        assert!(out_rem1.stopped);
    }

    #[test]
    fn batch_mtp_target_depth_scales_cleanly() {
        assert_eq!(batch_mtp_target_depth(1, 3), 3);
        assert_eq!(batch_mtp_target_depth(2, 3), 1);
        assert_eq!(batch_mtp_target_depth(1, 2), 2);
        assert_eq!(batch_mtp_target_depth(2, 1), 1);
    }

    struct StubLazyGrammar {
        active: bool,
        trigger_tok: u32,
        forbidden_tok: u32,
        replacement_tok: u32,
    }

    impl M5DecodeGrammar for StubLazyGrammar {
        fn is_active(&self) -> bool {
            self.active
        }
        fn observe_unconstrained(&mut self, _tok: &TekkenTokenizer, tok_id: u32) {
            if tok_id == self.trigger_tok {
                self.active = true;
            }
        }
        fn accepts_token(&self, _tok: &TekkenTokenizer, tok_id: u32) -> bool {
            tok_id != self.forbidden_tok
        }
        fn advance_active(&mut self, _tok: &TekkenTokenizer, _tok_id: u32) {}
        fn select_next_token(
            &mut self,
            _tok: &TekkenTokenizer,
            _logits: &[f32],
            _sample: Mistral5SampleParams,
            _rng: &mut SplitMix64,
            _rem_tokens: usize,
        ) -> u32 {
            self.replacement_tok
        }
    }

    fn mini_tekken_for_mtp_test() -> Result<TekkenTokenizer, Box<dyn std::error::Error>> {
        let dir =
            std::env::temp_dir().join(format!("oxil_m5_batch_mtp_tok_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let specials: Vec<serde_json::Value> = (0u32..40u32)
            .map(|r| serde_json::json!({"rank": r, "token_str": format!("<s{r}>"), "is_control": true}))
            .collect();
        let vocab = vec![serde_json::json!({"rank": 0, "token_bytes": "QQ=="})];
        let cfg = serde_json::json!({
            "config": {
                "pattern": ".",
                "num_vocab_tokens": 41,
                "default_vocab_size": 41,
                "default_num_special_tokens": 40,
                "version": "v15",
            },
            "special_tokens": specials,
            "vocab": vocab,
        });
        std::fs::write(dir.join("tekken.json"), serde_json::to_vec(&cfg)?)?;
        let tok = TekkenTokenizer::load(&dir)?;
        let _ = std::fs::remove_dir_all(&dir);
        Ok(tok)
    }

    #[test]
    fn verify_row_enforces_lazy_grammar_and_mid_draft_trigger()
    -> Result<(), Box<dyn std::error::Error>> {
        let greedy = Mistral5SampleParams::default();
        let tok = mini_tekken_for_mtp_test()?;

        // 1. Mid-draft `[TOOL_CALLS]` trigger (tok 7): commits strictly before tok 7 so tok 7 is
        //    re-fed with CPU logits enabled on the next verify step (zero KV corruption).
        let mut s_trig = mk_dummy_stream(greedy, 16);
        s_trig.job.lazy_grammar = Some(Box::new(StubLazyGrammar {
            active: false,
            trigger_tok: 7,
            forbidden_tok: 99,
            replacement_tok: 12,
        }));
        let out_trig = verify_row_tokens(
            &mut s_trig,
            Some(&tok),
            &[5, 7, 8],
            &[5, 7, 8, 9],
            None,
            16,
            2,
        );
        assert!(
            s_trig
                .job
                .lazy_grammar
                .as_deref()
                .is_some_and(M5DecodeGrammar::is_active)
        );
        assert_eq!(out_trig.accepted_in_verify, 2);
        assert_eq!(out_trig.emitted, vec![5, 7]);
        assert_eq!(out_trig.next_tok, 7);
        assert!(!out_trig.stopped);

        // 2. Active grammar blocks forbidden drafted token (tok 9) and resamples valid replacement (12).
        let mut s_act = mk_dummy_stream(greedy, 16);
        s_act.job.lazy_grammar = Some(Box::new(StubLazyGrammar {
            active: true,
            trigger_tok: 7,
            forbidden_tok: 9,
            replacement_tok: 12,
        }));
        let fake_logits = vec![0.0f32; 4 * 16];
        let out_act = verify_row_tokens(
            &mut s_act,
            Some(&tok),
            &[5, 9, 8],
            &[5, 9, 8, 10],
            Some(&fake_logits),
            16,
            2,
        );
        assert_eq!(out_act.accepted_in_verify, 2);
        assert_eq!(out_act.emitted, vec![5, 12]);
        assert_eq!(out_act.next_tok, 12);
        assert!(!out_act.stopped);
        Ok(())
    }
}
