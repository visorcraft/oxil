//! Continuous batching worker (`Mistral5BatchWorker`) for Mistral 5 Direct Metal 4 HTTP serving.
//! Serves `OpenAI` & Anthropic requests (`B = 1` fast path + `B = 2..32` lockstep batching).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use oxil_engine::{
    Mistral5LazyToolDecoder, StructuredOutputConstraint, m5_lazy_tool_grammar_enabled,
};
use oxil_models::{
    M5_MAX_BATCH_STREAMS, M5DecodeGrammar, M5PrefillReport, M5SlotCheckpoint, M5ThinkBudgetGuard,
    M5YieldableOutcome, Mistral5BatchSlotGuard, Mistral5DecodeStats, Mistral5Model,
    Mistral5SampleParams, Mistral5SessionManager, ModelError, SplitMix64, TekkenTokenizer,
    filter_m5_grammar_token,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::mistral5_batch_mtp::M5BatchMtpState;
use crate::mistral5_constrained::run_constrained_job;
use crate::mistral5_routes::M5PreparedPrompt;

const SHORT_SIDE_CALL_MAX_TOKENS: usize = 2_048;
const SHORT_QUEUED_MAX_TOKENS: usize = 4_096;
const SHORT_SIDE_FINISH_GRACE_TOKENS: usize = 1_024;
const HEAVY_PREFILL_DEFER_TOKENS: usize = 8_192;

/// Incremental token or completion event emitted by [`Mistral5BatchWorker`].
pub(crate) enum M5StreamEvent {
    /// One generated Tekken token ID (including EOS if encountered).
    Token(u32),
    /// Normal completion or cancellation with full decode + prefill telemetry.
    Done {
        stats: Mistral5DecodeStats,
        prefill: M5PrefillReport,
    },
    /// Model or Metal execution error.
    Error(ModelError),
}

/// Live concurrency snapshot exposed on `/health`.
#[derive(Debug, Clone, Copy, Default)]
pub struct M5BatchStats {
    /// Streams currently prefilling or decoding on GPU.
    pub active_requests: usize,
    /// Requests waiting in the admission queue.
    pub queued_requests: usize,
    /// Maximum concurrent streams permitted (`1..=32`).
    pub max_batch_size: usize,
}

pub(crate) struct M5BatchJob {
    pub(crate) prepared: M5PreparedPrompt,
    pub(crate) max_tokens: usize,
    pub(crate) sample: Mistral5SampleParams,
    pub(crate) constraint: Option<StructuredOutputConstraint>,
    pub(crate) lazy_grammar: Option<Box<dyn M5DecodeGrammar>>,
    pub(crate) cancel: CancellationToken,
    pub(crate) event_tx: mpsc::UnboundedSender<M5StreamEvent>,
}

/// Builds a lazy trigger-on-`[TOOL_CALLS]` grammar for Mistral 5 `tool_choice: "auto"` requests
/// (`None` when an explicit constraint is active, `tools` is empty, or disabled via env).
pub(crate) fn build_m5_lazy_tool_grammar(
    tok: &TekkenTokenizer,
    tools: &[serde_json::Value],
    constraint: Option<&StructuredOutputConstraint>,
) -> Option<Box<dyn M5DecodeGrammar>> {
    if constraint.is_some() || tools.is_empty() || !m5_lazy_tool_grammar_enabled() {
        return None;
    }
    let names: Vec<String> = tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(serde_json::Value::as_str)
                .or_else(|| t.get("name").and_then(serde_json::Value::as_str))
                .map(str::to_owned)
        })
        .collect();
    Mistral5LazyToolDecoder::new(tok, names).map(|d| Box::new(d) as Box<dyn M5DecodeGrammar>)
}

pub(crate) struct ActiveBatchStream<S = Mistral5BatchSlotGuard> {
    pub(crate) slot: S,
    pub(crate) job: M5BatchJob,
    pub(crate) next_input_token: u32,
    pub(crate) rng: SplitMix64,
    pub(crate) think_guard: M5ThinkBudgetGuard,
    pub(crate) generated_count: usize,
    pub(crate) stats: Mistral5DecodeStats,
    pub(crate) prefill: M5PrefillReport,
    pub(crate) prefill_checkpoint: Option<M5SlotCheckpoint>,
    pub(crate) mtp: M5BatchMtpState,
    pub(crate) decode_start: Instant,
}

struct QueueCounters {
    total: AtomicUsize,
    short: AtomicUsize,
    unconstrained: AtomicUsize,
}

impl QueueCounters {
    fn new() -> Self {
        Self {
            total: AtomicUsize::new(0),
            short: AtomicUsize::new(0),
            unconstrained: AtomicUsize::new(0),
        }
    }

    fn inc(&self, prompt_len: usize, has_constraint: bool) {
        self.total.fetch_add(1, Ordering::AcqRel);
        if prompt_len <= SHORT_QUEUED_MAX_TOKENS {
            self.short.fetch_add(1, Ordering::AcqRel);
        }
        if !has_constraint {
            self.unconstrained.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn dec(&self, job: &M5BatchJob) {
        self.total.fetch_sub(1, Ordering::AcqRel);
        if job.prepared.prompt_ids.len() <= SHORT_QUEUED_MAX_TOKENS {
            self.short.fetch_sub(1, Ordering::AcqRel);
        }
        if job.constraint.is_none() {
            self.unconstrained.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Handle to the dedicated Mistral 5 continuous-batching worker thread (`Send + Sync`).
pub struct Mistral5BatchWorker {
    tx: Mutex<Option<mpsc::UnboundedSender<M5BatchJob>>>,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
    active: Arc<AtomicUsize>,
    queued: Arc<QueueCounters>,
    max_batch_size: usize,
}

impl Drop for Mistral5BatchWorker {
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
        if let Ok(mut g) = self.worker.lock()
            && let Some(h) = g.take()
        {
            let _ = h.join();
        }
    }
}

impl Mistral5BatchWorker {
    /// Spawns the dedicated Mistral 5 continuous-batching worker thread.
    pub fn spawn(
        sessions: Arc<Mistral5SessionManager>,
        max_batch_size: usize,
    ) -> Result<Self, ModelError> {
        let cap = max_batch_size.clamp(1, M5_MAX_BATCH_STREAMS);
        let (tx, rx) = mpsc::unbounded_channel();
        let active = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(QueueCounters::new());
        let active_bg = Arc::clone(&active);
        let queued_bg = Arc::clone(&queued);
        let handle = thread::Builder::new()
            .name("oxil-m5-batch".to_owned())
            .spawn(move || {
                run_worker_loop(&sessions, rx, &active_bg, &queued_bg, cap);
            })
            .map_err(|e| {
                ModelError::UnsupportedFormat(format!(
                    "failed to spawn Mistral 5 batch worker: {e}"
                ))
            })?;
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            active,
            queued,
            max_batch_size: cap,
        })
    }

    /// Returns live concurrency counters for `/health`.
    #[must_use]
    pub fn stats(&self) -> M5BatchStats {
        M5BatchStats {
            active_requests: self.active.load(Ordering::Acquire),
            queued_requests: self.queued.total.load(Ordering::Acquire),
            max_batch_size: self.max_batch_size,
        }
    }

    /// Submits a prepared Mistral 5 prompt and returns its streaming event channel.
    pub(crate) fn submit(
        &self,
        prepared: M5PreparedPrompt,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        constraint: Option<StructuredOutputConstraint>,
        lazy_grammar: Option<Box<dyn M5DecodeGrammar>>,
        cancel: CancellationToken,
    ) -> mpsc::UnboundedReceiver<M5StreamEvent> {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        self.queued
            .inc(prepared.prompt_ids.len(), constraint.is_some());
        let job = M5BatchJob {
            prepared,
            max_tokens,
            sample,
            constraint,
            lazy_grammar,
            cancel,
            event_tx,
        };
        let failed = match self.tx.lock().ok().and_then(|g| g.clone()) {
            Some(tx) => tx.send(job).err().map(|e| e.0),
            None => Some(job),
        };
        if let Some(j) = failed {
            self.queued.dec(&j);
            let _ = j
                .event_tx
                .send(M5StreamEvent::Error(ModelError::UnsupportedFormat(
                    "Mistral 5 batch worker stopped".into(),
                )));
        }
        event_rx
    }
}

fn drain_and_prune_queue(
    rx: &mut mpsc::UnboundedReceiver<M5BatchJob>,
    pending: &mut VecDeque<M5BatchJob>,
    queued: &QueueCounters,
) {
    while let Ok(job) = rx.try_recv() {
        if job.cancel.is_cancelled() || job.event_tx.is_closed() {
            queued.dec(&job);
            continue;
        }
        pending.push_back(job);
    }
    let mut i = 0usize;
    while i < pending.len() {
        if pending[i].cancel.is_cancelled() || pending[i].event_tx.is_closed() {
            if let Some(dead) = pending.remove(i) {
                queued.dec(&dead);
            }
        } else {
            i += 1;
        }
    }
}

/// Picks a solo fast-lane job when `active` is empty:
/// - `max_batch_size <= 1`, `pending.len() == 1`, or FIFO front is grammar-constrained -> pop front.
/// - `pending.len() >= 2` with exactly one unconstrained tiny side-call (`<= 1K`) alongside only
///   huge cold prefills (`> 2K`) -> runs the tiny side-call first (~1.5 s at 48 tok/s MTP) so it
///   never stalls behind a 90 s prefill, and the long coding turn immediately gets pure `B=1` MTP.
fn pop_solo_fast_lane(
    pending: &mut VecDeque<M5BatchJob>,
    max_batch_size: usize,
) -> Option<M5BatchJob> {
    if pending.is_empty() {
        return None;
    }
    if max_batch_size <= 1
        || pending.len() == 1
        || pending.front().is_some_and(|j| j.constraint.is_some())
    {
        return pending.pop_front();
    }
    let mut short_idx: Option<usize> = None;
    for (idx, job) in pending.iter().enumerate() {
        if job.constraint.is_some() {
            return None;
        }
        let len = job.prepared.prompt_ids.len();
        if len <= SHORT_SIDE_CALL_MAX_TOKENS {
            if short_idx.is_some() {
                return None;
            }
            short_idx = Some(idx);
        } else if len <= SHORT_QUEUED_MAX_TOKENS {
            return None;
        }
    }
    short_idx.and_then(|idx| pending.remove(idx))
}

pub(crate) fn finish_active_stream<S, F>(mut finished: ActiveBatchStream<S>, on_finish: &mut F)
where
    F: FnMut(S, Vec<u32>, Vec<(usize, [u8; 32])>, Option<M5SlotCheckpoint>),
{
    finished.stats.decode_ms += finished.decode_start.elapsed().as_secs_f64() * 1000.0;
    let _ = finished.job.event_tx.send(M5StreamEvent::Done {
        stats: finished.stats,
        prefill: finished.prefill,
    });
    on_finish(
        finished.slot,
        finished.job.prepared.prompt_ids,
        finished.job.prepared.media_spans,
        finished.prefill_checkpoint,
    );
}

fn prune_cancelled_active<S, F>(active: &mut Vec<ActiveBatchStream<S>>, on_finish: &mut F)
where
    F: FnMut(S, Vec<u32>, Vec<(usize, [u8; 32])>, Option<M5SlotCheckpoint>),
{
    let mut p_idx = 0usize;
    while p_idx < active.len() {
        if active[p_idx].job.cancel.is_cancelled() || active[p_idx].job.event_tx.is_closed() {
            let finished = active.remove(p_idx);
            finish_active_stream(finished, on_finish);
        } else {
            p_idx += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_batch_step_outputs<S, F>(
    active: &mut Vec<ActiveBatchStream<S>>,
    tok: Option<&TekkenTokenizer>,
    argmax_toks: &[u32],
    logits_buf: &[f32],
    has_cpu_logits: bool,
    vocab: usize,
    eos: u32,
    step_ms: f64,
    on_finish: &mut F,
) where
    F: FnMut(S, Vec<u32>, Vec<(usize, [u8; 32])>, Option<M5SlotCheckpoint>),
{
    let mut i = 0usize;
    let mut row = 0usize;
    while i < active.len() {
        let argmax = argmax_toks.get(row).copied().unwrap_or(eos);
        let row_logits = if has_cpu_logits {
            logits_buf.get(row * vocab..(row + 1) * vocab)
        } else {
            None
        };
        let logits_row = if active[i].job.sample.temperature > 0.0 {
            row_logits
        } else {
            None
        };
        row += 1;
        let sampled_tok = Mistral5Model::sample_batch_row(
            argmax,
            logits_row,
            active[i].job.sample,
            &mut active[i].rng,
        );
        let gen_so_far = active[i].generated_count;
        let guarded_tok = active[i]
            .think_guard
            .filter_and_observe(sampled_tok, gen_so_far);
        let rem = active[i].job.max_tokens.saturating_sub(gen_so_far);
        let next_tok = if let Some(t) = tok {
            let st = &mut active[i];
            let sample = st.job.sample;
            filter_m5_grammar_token(
                st.job.lazy_grammar.as_deref_mut(),
                t,
                guarded_tok,
                row_logits,
                sample,
                &mut st.rng,
                rem,
            )
        } else {
            guarded_tok
        };
        active[i].stats.verify_steps += 1;
        active[i].stats.verify_ms += step_ms;
        active[i].generated_count += 1;
        active[i].stats.completion_tokens = active[i].generated_count;
        let ok_send = active[i]
            .job
            .event_tx
            .send(M5StreamEvent::Token(next_tok))
            .is_ok();
        let done = !ok_send
            || next_tok == eos
            || active[i].generated_count >= active[i].job.max_tokens
            || active[i].job.cancel.is_cancelled();
        if done {
            let finished = active.remove(i);
            finish_active_stream(finished, on_finish);
        } else {
            active[i].next_input_token = next_tok;
            i += 1;
        }
    }
}

fn run_worker_loop(
    sessions: &Arc<Mistral5SessionManager>,
    mut rx: mpsc::UnboundedReceiver<M5BatchJob>,
    active_ctr: &AtomicUsize,
    queued: &QueueCounters,
    max_batch_size: usize,
) {
    let mut pending: VecDeque<M5BatchJob> = VecDeque::new();
    let mut active: Vec<ActiveBatchStream> = Vec::new();
    let mut logits_buf: Vec<f32> = Vec::new();
    let model = Arc::clone(sessions.model());
    let eos = model.tokenizer.eos_id().0;
    let think_open = model.tokenizer.special_id("[THINK]").map_or(34, |t| t.0);
    let think_close = model.tokenizer.special_id("[/THINK]").map_or(35, |t| t.0);
    let vocab = model.config.vocab_size;

    let mut commit_finished = |slot: Mistral5BatchSlotGuard,
                               prompt_tokens: Vec<u32>,
                               media_spans: Vec<(usize, [u8; 32])>,
                               cp: Option<M5SlotCheckpoint>| {
        sessions.commit_batch_slot(slot, prompt_tokens, media_spans, cp);
    };

    loop {
        if active.is_empty() && pending.is_empty() {
            let Some(first) = rx.blocking_recv() else {
                break;
            };
            if first.cancel.is_cancelled() || first.event_tx.is_closed() {
                queued.dec(&first);
            } else {
                pending.push_back(first);
            }
        }
        drain_and_prune_queue(&mut rx, &mut pending, queued);

        // Solo `B = 1` fast path (yields at next MTP boundary if an unconstrained peer arrives).
        if active.is_empty()
            && let Some(mut job) = pop_solo_fast_lane(&mut pending, max_batch_size)
        {
            queued.dec(&job);
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                continue;
            }
            active_ctr.store(1, Ordering::Release);
            if let Some(constraint) = job.constraint.take() {
                run_constrained_job(sessions, job, &constraint);
                active_ctr.store(0, Ordering::Release);
                continue;
            }
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let yield_ok = max_batch_size > 1;
            let is_short_side = job.prepared.prompt_ids.len() <= SHORT_SIDE_CALL_MAX_TOKENS;
            let emitted = AtomicUsize::new(0);
            let res = sessions.generate_session_yieldable_with_grammar(
                &job.prepared.prompt_ids,
                job.prepared.as_multimodal(),
                job.max_tokens,
                job.sample,
                job.lazy_grammar.as_deref_mut(),
                |tok| {
                    if cancel_ref.is_cancelled() {
                        return false;
                    }
                    emitted.fetch_add(1, Ordering::Relaxed);
                    tx_ref.send(M5StreamEvent::Token(tok)).is_ok()
                },
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
                || {
                    if !yield_ok || queued.unconstrained.load(Ordering::Acquire) == 0 {
                        return false;
                    }
                    if is_short_side
                        && emitted.load(Ordering::Relaxed) < SHORT_SIDE_FINISH_GRACE_TOKENS
                        && queued.short.load(Ordering::Acquire) == 0
                    {
                        return false;
                    }
                    true
                },
            );
            match res {
                Ok(M5YieldableOutcome::Completed { stats, prefill, .. }) => {
                    let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                    active_ctr.store(0, Ordering::Release);
                }
                Ok(M5YieldableOutcome::Yielded {
                    batch_slot,
                    next_input_token,
                    rng,
                    think_guard,
                    generated_count,
                    stats,
                    prefill,
                }) => {
                    active.push(ActiveBatchStream {
                        slot: batch_slot,
                        job,
                        next_input_token,
                        rng,
                        think_guard,
                        generated_count,
                        stats,
                        prefill,
                        // Yielded solo stream's original HotSlot already holds its pre-decode checkpoint.
                        prefill_checkpoint: None,
                        mtp: M5BatchMtpState::new(model.config.mtp_depth),
                        decode_start: Instant::now(),
                    });
                }
                Err(err) => {
                    let _ = job.event_tx.send(M5StreamEvent::Error(err));
                    active_ctr.store(0, Ordering::Release);
                }
            }
            continue;
        }

        // Prune cancelled active streams immediately BEFORE prefilling newly queued requests.
        prune_cancelled_active(&mut active, &mut commit_finished);

        // Admit waiting jobs into isolated batch slots up to `max_batch_size`.
        // Grammar-constrained jobs stay queued until `active` drains so they run solo on
        // `run_constrained_job` without degrading lockstep `B >= 2` throughput.
        while active.len() < max_batch_size {
            drain_and_prune_queue(&mut rx, &mut pending, queued);
            if pending.front().is_some_and(|j| j.constraint.is_some()) {
                break;
            }
            // Never freeze active decoding streams behind a multi-minute cold prefill (>8K).
            if !active.is_empty()
                && pending.front().is_some_and(|j| {
                    sessions
                        .estimate_uncached_tokens(&j.prepared.prompt_ids, &j.prepared.media_spans)
                        > HEAVY_PREFILL_DEFER_TOKENS
                })
            {
                break;
            }
            let Some(mut job) = pending.pop_front() else {
                break;
            };
            let had_active = !active.is_empty();
            queued.dec(&job);
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                continue;
            }
            active_ctr.store(active.len() + 1, Ordering::Release);
            let need_logits = job.sample.temperature > 0.0;
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let admit_t0 = Instant::now();
            let prep_res = sessions.prepare_batch_slot(
                &job.prepared.prompt_ids,
                job.prepared.as_multimodal(),
                job.max_tokens,
                need_logits,
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
            );
            if !active.is_empty() {
                let admit_dt = admit_t0.elapsed();
                let now = Instant::now();
                for s in &mut active {
                    s.decode_start = s.decode_start.checked_add(admit_dt).unwrap_or(now);
                }
            }
            match prep_res {
                Ok(Some(prep)) => {
                    let mut rng = SplitMix64::new(job.sample.seed);
                    let mut stats = Mistral5DecodeStats {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        prefill_ms: prep.prefill.prefill_ms + prep.prefill.ssd_hydrate_ms,
                        mtp_used: false,
                        ..Mistral5DecodeStats::default()
                    };
                    if job.max_tokens == 0 {
                        let _ = job.event_tx.send(M5StreamEvent::Done {
                            stats,
                            prefill: prep.prefill,
                        });
                        sessions.commit_batch_slot(
                            prep.slot,
                            job.prepared.prompt_ids,
                            job.prepared.media_spans,
                            prep.prefill_checkpoint,
                        );
                        continue;
                    }
                    let mut think_guard =
                        M5ThinkBudgetGuard::new(think_open, think_close, eos, job.max_tokens);
                    let first_tok = think_guard.filter_and_observe(
                        Mistral5Model::sample_batch_row(
                            prep.first_argmax,
                            need_logits.then_some(prep.first_logits.as_slice()),
                            job.sample,
                            &mut rng,
                        ),
                        0,
                    );
                    if let Some(g) = job.lazy_grammar.as_deref_mut() {
                        g.observe_unconstrained(&model.tokenizer, first_tok);
                    }
                    stats.completion_tokens = 1;
                    let ok_send = job.event_tx.send(M5StreamEvent::Token(first_tok)).is_ok();
                    if !ok_send
                        || first_tok == eos
                        || job.max_tokens <= 1
                        || job.cancel.is_cancelled()
                    {
                        let _ = job.event_tx.send(M5StreamEvent::Done {
                            stats,
                            prefill: prep.prefill,
                        });
                        sessions.commit_batch_slot(
                            prep.slot,
                            job.prepared.prompt_ids,
                            job.prepared.media_spans,
                            prep.prefill_checkpoint,
                        );
                    } else {
                        active.push(ActiveBatchStream {
                            slot: prep.slot,
                            job,
                            next_input_token: first_tok,
                            rng,
                            think_guard,
                            generated_count: 1,
                            stats,
                            prefill: prep.prefill,
                            prefill_checkpoint: prep.prefill_checkpoint,
                            mtp: M5BatchMtpState::new(model.config.mtp_depth),
                            decode_start: Instant::now(),
                        });
                    }
                }
                Ok(None) => {
                    let stats = Mistral5DecodeStats {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        ..Mistral5DecodeStats::default()
                    };
                    let prefill = M5PrefillReport {
                        prompt_tokens: job.prepared.prompt_ids.len(),
                        cancelled_in_prefill: true,
                        ..M5PrefillReport::default()
                    };
                    let _ = job.event_tx.send(M5StreamEvent::Done { stats, prefill });
                }
                Err(err) => {
                    let _ = job.event_tx.send(M5StreamEvent::Error(err));
                }
            }
            drain_and_prune_queue(&mut rx, &mut pending, queued);
            if had_active {
                break;
            }
        }

        // Prune cancelled / closed streams before GPU dispatch, sending real Done metrics.
        prune_cancelled_active(&mut active, &mut commit_finished);
        active_ctr.store(active.len(), Ordering::Release);
        if active.is_empty() {
            continue;
        }

        if crate::mistral5_batch_mtp::can_run_batch_mtp(&model, &active) {
            if let Err(err) = crate::mistral5_batch_mtp::run_batch_mtp_step(
                &model,
                &mut active,
                &mut logits_buf,
                vocab,
                eos,
                &mut commit_finished,
            ) {
                broadcast_batch_err(&mut active, &err);
            }
            active_ctr.store(active.len(), Ordering::Release);
            continue;
        }
        for st in &mut active {
            st.mtp.clear_prefetch();
        }
        let slot_ids: Vec<u32> = active.iter().map(|st| st.slot.slot_id()).collect();
        let in_toks: Vec<u32> = active.iter().map(|st| st.next_input_token).collect();
        let any_sampled = active.iter().any(|st| st.job.sample.temperature > 0.0);
        let any_grammar_active = active.iter().any(|st| {
            st.job
                .lazy_grammar
                .as_deref()
                .is_some_and(M5DecodeGrammar::is_active)
        });
        let any_need_logits = any_sampled || any_grammar_active;
        let use_gpu_sample =
            any_sampled && !any_grammar_active && oxil_models::m5_gpu_sample_enabled();
        let t_step = Instant::now();
        let step_res = if use_gpu_sample {
            let samples: Vec<_> = active.iter().map(|st| st.job.sample).collect();
            let mut rngs: Vec<_> = active.iter_mut().map(|st| &mut st.rng).collect();
            model.forward_batch_step_sampled(&slot_ids, &in_toks, &samples, &mut rngs)
        } else {
            model.forward_batch_step(&slot_ids, &in_toks, any_need_logits, &mut logits_buf)
        };
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        match step_res {
            Ok(argmax_toks) => apply_batch_step_outputs(
                &mut active,
                Some(&model.tokenizer),
                &argmax_toks,
                &logits_buf,
                any_need_logits && !use_gpu_sample,
                vocab,
                eos,
                step_ms,
                &mut commit_finished,
            ),
            Err(err) => broadcast_batch_err(&mut active, &err),
        }
        active_ctr.store(active.len(), Ordering::Release);
    }
}

fn broadcast_batch_err(active: &mut Vec<ActiveBatchStream>, err: &ModelError) {
    let msg = err.to_string();
    for st in active.drain(..) {
        let e = match *err {
            ModelError::GpuStall { secs } => ModelError::GpuStall { secs },
            _ => ModelError::UnsupportedFormat(msg.clone()),
        };
        let _ = st.job.event_tx.send(M5StreamEvent::Error(e));
    }
}

#[cfg(test)]
#[path = "mistral5_batch_tests.rs"]
mod tests;
