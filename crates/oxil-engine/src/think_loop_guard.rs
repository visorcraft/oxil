//! Zero-overhead `<think>` repetition-loop detector for exact periodic AND paraphrased attractors.
//!
//! Catches BOTH:
//! 1. Exact periodic token cycles inside `<think>` (`period 1..=48` repeated `6..=16` times), AND
//! 2. Near-duplicate / paraphrased sentence loops inside `<think>` (rolling 512-token 8-gram
//!    saturation where >= 65% of 8-grams are verbatim repeats and a single 8-gram occurs >= 6x).
//!
//! Allows the caller to inject `</think>` cleanly and resume answering in `content` instead of
//! burning minutes and blowing up context with degenerate loops. Disabled via
//! `OXIL_THINK_LOOP_GUARD=0` (or `"false"` / `"off"`). Never triggers outside `<think>`.

use std::collections::HashMap;

use oxil_backend::TokenId;

/// Maximum sliding window of recent `<think>` tokens retained for exact and n-gram checks.
const MAX_WINDOW_TOKENS: usize = 640;
/// Maximum cycle length checked (`1..=48` tokens covers short `A B` locks and full sentences).
const MAX_PERIOD: usize = 48;
/// Tail window inspected for near-duplicate / paraphrased 8-gram saturation.
const NGRAM_WINDOW: usize = 512;
/// Fixed n-gram length (8 tokens ~= 6-8 English words) preventing false positives on short terms.
const NGRAM_LEN: usize = 8;
/// Stride (in `<think>` tokens) between 8-gram saturation checks (~5 us every 32 tokens = 0% cost).
const NGRAM_CHECK_STRIDE: usize = 32;
/// Minimum occurrences of a single 8-gram inside `NGRAM_WINDOW` required for paraphrase detection.
const NGRAM_MIN_MAX_FREQ: usize = 6;
/// Maximum unique 8-gram percentage (`<= 35%`, i.e., `>= 65%` verbatim 8-gram duplication).
const NGRAM_MAX_UNIQUE_PCT: usize = 35;

/// Lightweight tail-repetition detector scoped strictly to `<think>` reasoning tokens.
#[derive(Debug, Clone)]
pub(crate) struct ThinkLoopGuard {
    enabled: bool,
    closed_once: bool,
    seen_in_think: usize,
    recent: Vec<u32>,
}

impl ThinkLoopGuard {
    /// Creates a guard honoring `OXIL_THINK_LOOP_GUARD` (enabled by default).
    #[must_use]
    pub(crate) fn new() -> Self {
        let enabled = !matches!(
            std::env::var("OXIL_THINK_LOOP_GUARD").as_deref(),
            Ok("0" | "false" | "FALSE" | "off" | "OFF")
        );
        Self::with_enabled(enabled)
    }

    /// Deterministic constructor for unit tests and explicit enable/disable control.
    #[must_use]
    pub(crate) fn with_enabled(enabled: bool) -> Self {
        Self {
            enabled,
            closed_once: false,
            seen_in_think: 0,
            recent: Vec::new(),
        }
    }

    /// Observes a token emitted during generation.
    ///
    /// Returns `true` iff `in_think` is true and the tail of `<think>` has entered a strict
    /// periodic cycle or near-duplicate paraphrased sentence loop. Once `in_think` becomes `false`
    /// after observing `<think>` tokens (or once triggered), the guard disarms permanently.
    pub(crate) fn observe(&mut self, tok: TokenId, in_think: bool) -> bool {
        if !self.enabled || self.closed_once {
            return false;
        }
        if !in_think {
            if !self.recent.is_empty() {
                self.closed_once = true;
                self.recent.clear();
            }
            return false;
        }
        if self.recent.len() == MAX_WINDOW_TOKENS {
            self.recent.drain(..MAX_WINDOW_TOKENS - NGRAM_WINDOW);
        }
        self.recent.push(tok.0);
        self.seen_in_think += 1;
        let periodic = self.is_periodic_tail_loop();
        let saturated = !periodic
            && self.recent.len() >= NGRAM_WINDOW
            && self.seen_in_think.is_multiple_of(NGRAM_CHECK_STRIDE)
            && self.is_ngram_saturated_loop();
        if periodic || saturated {
            self.closed_once = true;
            self.recent.clear();
            return true;
        }
        false
    }

    fn is_periodic_tail_loop(&self) -> bool {
        let n = self.recent.len();
        if n < 16 {
            return false;
        }
        let max_p = MAX_PERIOD.min(n / 6);
        for p in 1..=max_p {
            let min_reps = min_reps_for_period(p);
            let need = p * min_reps;
            if n < need {
                continue;
            }
            // Fast pre-check on last token before scanning full slice.
            if self.recent[n - 1] != self.recent[n - 1 - p] {
                continue;
            }
            let start = n - need;
            let mut matched = true;
            for i in (start + p)..n {
                if self.recent[i] != self.recent[i - p] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        false
    }

    fn is_ngram_saturated_loop(&self) -> bool {
        let n = self.recent.len();
        if n < NGRAM_WINDOW {
            return false;
        }
        let tail = &self.recent[n - NGRAM_WINDOW..];
        let total = NGRAM_WINDOW - NGRAM_LEN + 1;
        let mut counts: HashMap<&[u32], usize> = HashMap::with_capacity(total / 2);
        let mut max_freq = 0usize;
        for win in tail.windows(NGRAM_LEN) {
            let c = counts.entry(win).or_insert(0);
            *c += 1;
            if *c > max_freq {
                max_freq = *c;
            }
        }
        max_freq >= NGRAM_MIN_MAX_FREQ && counts.len() * 100 <= total * NGRAM_MAX_UNIQUE_PCT
    }
}

#[inline]
const fn min_reps_for_period(period: usize) -> usize {
    if period <= 4 {
        16
    } else if period <= 12 {
        10
    } else {
        6
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_short_ab_lock_inside_think() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        let mut fired_at = None;
        for step in 0..40 {
            let tok = TokenId(if step % 2 == 0 { 10 } else { 20 });
            if g.observe(tok, true) {
                fired_at = Some(step + 1);
                break;
            }
        }
        // Period 2 needs 16 consecutive repetitions = 32 tokens.
        assert_eq!(fired_at, Some(32));
        // Disarmed after triggering.
        assert!(!g.observe(TokenId(10), true));
    }

    #[test]
    fn detects_sentence_loop_inside_think() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        let phrase: Vec<u32> = (100..118).collect(); // period 18 -> needs 6 reps = 108 tokens
        let mut fired_at = None;
        let mut total = 0usize;
        for _ in 0..8 {
            for &id in &phrase {
                total += 1;
                if g.observe(TokenId(id), true) {
                    fired_at = Some(total);
                    break;
                }
            }
            if fired_at.is_some() {
                break;
            }
        }
        assert_eq!(fired_at, Some(18 * 6));
    }

    #[test]
    fn detects_paraphrased_alternating_sentence_loop_inside_think() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        // Alternating paraphrases sharing core 8-grams (never exact periodic!) — mirrors Hermes
        // `executecode` loop where the model loops between 3 slightly different phrasings.
        let p1: Vec<u32> = (1000..1026).collect();
        let p2: Vec<u32> = std::iter::once(2001)
            .chain(1002..1024)
            .chain(std::iter::once(2002))
            .collect();
        let p3: Vec<u32> = std::iter::once(3001)
            .chain(1003..1026)
            .chain([3002, 3003])
            .collect();
        let variants = [&p1, &p2, &p3];
        let mut fired_at = None;
        let mut total = 0usize;
        for turn in 0..40 {
            // Non-periodic pseudo-random selection so exact period detector cannot match.
            let v = variants[(turn * 7 + (turn / 3)) % 3];
            for &id in v {
                total += 1;
                if g.observe(TokenId(id), true) {
                    fired_at = Some(total);
                    break;
                }
            }
            if fired_at.is_some() {
                break;
            }
        }
        assert!(
            matches!(fired_at, Some(t) if (512..=640).contains(&t)),
            "expected paraphrase loop to fire within 512..=640 tokens, got {fired_at:?}"
        );
    }

    #[test]
    fn ignores_normal_reasoning_and_post_think_content() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        // Long normal reasoning (1200 tokens) with repeated domain phrases (5 times total) never fires.
        for i in 0..1200u32 {
            let tok = if i % 240 < 12 {
                TokenId(500 + (i % 12))
            } else {
                TokenId(10_000 + i)
            };
            assert!(!g.observe(tok, true));
        }
        // Exits think -> guard permanently disarms
        assert!(!g.observe(TokenId(99), false));
        // Even 600 identical tokens in visible content never trigger
        for _ in 0..600 {
            assert!(!g.observe(TokenId(10), false));
        }
    }

    #[test]
    fn kill_switch_disables_guard() {
        let mut g = ThinkLoopGuard::with_enabled(false);
        for _ in 0..700 {
            assert!(!g.observe(TokenId(42), true));
        }
    }
}
