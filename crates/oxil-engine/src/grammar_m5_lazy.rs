//! Lazy post-trigger tool-call grammar for Mistral 5 (`tool_choice: "auto"`, Issue #88).
//!
//! Stays completely inactive (`0%` overhead) during `[THINK]...[/THINK]` and normal prose, then
//! activates immediately upon emitting `[TOOL_CALLS]` outside `[THINK]` to enforce:
//! - Valid declared tool name
//! - Exact `[ARGS]` delimiter
//! - Strict RFC-8259 JSON object (`{"key": value, ...}` — prevents missing `:` / `:"`)
//! - Optional parallel chained `[TOOL_CALLS]` calls and clean `</s>` termination.

use std::sync::OnceLock;

use oxil_backend::TokenId;
use oxil_models::{M5DecodeGrammar, Mistral5SampleParams, SplitMix64, TekkenTokenizer};

use crate::grammar_m5::M5ToolAutomaton;

/// Returns whether lazy trigger-on-`[TOOL_CALLS]` grammar is enabled for Mistral 5 `auto` mode
/// (default `true`; opt out via `OXIL_M5_LAZY_TOOL_GRAMMAR=0|false|off`).
#[must_use]
pub fn m5_lazy_tool_grammar_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_M5_LAZY_TOOL_GRAMMAR").map_or(true, |v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
    })
}

/// Lazy Mistral 5 tool-call grammar triggered on `[TOOL_CALLS]` outside `[THINK]`.
#[derive(Debug, Clone)]
pub struct Mistral5LazyToolDecoder {
    in_think: bool,
    active: Option<M5ToolAutomaton>,
    tool_names: Vec<String>,
    eos_id: TokenId,
    think_open_id: TokenId,
    think_close_id: TokenId,
    tool_calls_id: TokenId,
    args_id: TokenId,
}

impl Mistral5LazyToolDecoder {
    /// Creates a lazy tool-call grammar for the given declared tool names (`None` if empty).
    #[must_use]
    pub fn new(tok: &TekkenTokenizer, tool_names: Vec<String>) -> Option<Self> {
        let mut unique: Vec<String> = Vec::with_capacity(tool_names.len());
        for name in tool_names {
            if !name.is_empty() && !unique.contains(&name) {
                unique.push(name);
            }
        }
        if unique.is_empty() {
            return None;
        }
        Some(Self {
            in_think: false,
            active: None,
            tool_names: unique,
            eos_id: tok.eos_id(),
            think_open_id: tok.special_id("[THINK]").unwrap_or(TokenId(34)),
            think_close_id: tok.special_id("[/THINK]").unwrap_or(TokenId(35)),
            tool_calls_id: tok.special_id("[TOOL_CALLS]").unwrap_or(TokenId(9)),
            args_id: tok.special_id("[ARGS]").unwrap_or(TokenId(32)),
        })
    }

    fn accepts_active_with_mask(
        automaton: &M5ToolAutomaton,
        tok: &TekkenTokenizer,
        id: TokenId,
        eos_id: TokenId,
        first_mask: &[bool; 256],
    ) -> bool {
        if !tok.is_control_token(id) {
            let bytes = tok.token_bytes(id);
            if bytes.is_empty() || !first_mask[usize::from(bytes[0])] {
                return false;
            }
        }
        automaton.accepts_token(tok, id, eos_id)
    }
}

impl M5DecodeGrammar for Mistral5LazyToolDecoder {
    fn is_active(&self) -> bool {
        self.active.is_some()
    }

    fn observe_unconstrained(&mut self, _tok: &TekkenTokenizer, token_id: u32) {
        if self.active.is_some() {
            return;
        }
        let id = TokenId(token_id);
        if id == self.think_open_id {
            self.in_think = true;
        } else if id == self.think_close_id {
            self.in_think = false;
        } else if !self.in_think && id == self.tool_calls_id {
            self.active = Some(M5ToolAutomaton::new_after_tool_calls(
                self.tool_names.clone(),
                self.tool_calls_id,
                self.args_id,
            ));
        }
    }

    fn accepts_token(&self, tok: &TekkenTokenizer, token_id: u32) -> bool {
        let Some(ref automaton) = self.active else {
            return true;
        };
        let id = TokenId(token_id);
        let first_mask = automaton.allowed_first_bytes();
        Self::accepts_active_with_mask(automaton, tok, id, self.eos_id, &first_mask)
    }

    fn advance_active(&mut self, tok: &TekkenTokenizer, token_id: u32) {
        let Some(ref mut automaton) = self.active else {
            return;
        };
        let id = TokenId(token_id);
        if id != self.eos_id {
            automaton.advance(tok, id);
        }
    }

    fn select_next_token(
        &mut self,
        tok: &TekkenTokenizer,
        logits: &[f32],
        sample: Mistral5SampleParams,
        rng: &mut SplitMix64,
        _remaining_tokens: usize,
    ) -> u32 {
        let Some(ref automaton) = self.active else {
            return self.eos_id.0;
        };
        let first_mask = automaton.allowed_first_bytes();
        let vocab_n = logits.len().min(tok.vocab_size());
        let mut max_l = f32::NEG_INFINITY;
        let mut max_id: Option<TokenId> = None;
        for (i, &v) in logits[..vocab_n].iter().enumerate() {
            if v > max_l && v.is_finite() {
                let id = TokenId(u32::try_from(i).unwrap_or(0));
                if Self::accepts_active_with_mask(automaton, tok, id, self.eos_id, &first_mask) {
                    max_l = v;
                    max_id = Some(id);
                }
            }
        }
        let Some(best_id) = max_id else {
            return self.eos_id.0;
        };
        if !(sample.temperature > 0.0 && sample.temperature.is_finite()) {
            self.advance_active(tok, best_id.0);
            return best_id.0;
        }

        let temp = sample.temperature.max(1e-6);
        let inv_t = 1.0 / temp;
        let min_p = if sample.min_p.is_finite() && sample.min_p > 0.0 {
            sample.min_p.min(1.0)
        } else {
            0.0
        };
        let top_p = if sample.top_p.is_finite() {
            sample.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let log_cut = if min_p > 0.0 { min_p.ln() } else { -24.0 };
        let v_scan_cut = if top_p < 1.0 {
            max_l - 24.0 * temp
        } else {
            max_l + log_cut * temp
        };

        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(64);
        let mut sum_exp = 0.0f32;
        for (i, &v) in logits[..vocab_n].iter().enumerate() {
            if v >= v_scan_cut && v.is_finite() {
                let id = TokenId(u32::try_from(i).unwrap_or(0));
                if !Self::accepts_active_with_mask(automaton, tok, id, self.eos_id, &first_mask) {
                    continue;
                }
                let s = (v - max_l) * inv_t;
                let e = s.exp();
                sum_exp += e;
                if s >= log_cut && (min_p <= 0.0 || top_p < 1.0 || e >= min_p) {
                    cands.push((id.0, e));
                }
            }
        }
        if cands.is_empty() {
            self.advance_active(tok, best_id.0);
            return best_id.0;
        }

        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if sample.top_k > 0 && cands.len() > sample.top_k {
            cands.truncate(sample.top_k);
        }
        if top_p < 1.0 {
            let inv_sum = 1.0 / sum_exp.max(1e-30);
            for (_, p) in &mut cands {
                *p *= inv_sum;
            }
            if min_p > 0.0 {
                let cut = cands[0].1 * min_p;
                cands.retain(|&(_, p)| p >= cut);
                if cands.is_empty() {
                    self.advance_active(tok, best_id.0);
                    return best_id.0;
                }
            }
            let mut acc = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &cands {
                acc += p;
                keep += 1;
                if acc >= top_p {
                    break;
                }
            }
            cands.truncate(keep.max(1));
        }
        let renorm: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv_r = 1.0 / renorm.max(1e-30);
        let u = rng.next_f32();
        let mut acc = 0.0f32;
        let mut chosen = best_id.0;
        for &(id, p) in &cands {
            acc += p * inv_r;
            if u <= acc {
                chosen = id;
                break;
            }
        }
        self.advance_active(tok, chosen);
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn b64_bytes(bytes: &[u8]) -> String {
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = chunk.get(1).copied().unwrap_or(0);
            let b2 = chunk.get(2).copied().unwrap_or(0);
            out.push(TBL[usize::from(b0 >> 2)] as char);
            out.push(TBL[usize::from(((b0 & 0x03) << 4) | (b1 >> 4))] as char);
            out.push(if chunk.len() > 1 {
                TBL[usize::from(((b1 & 0x0f) << 2) | (b2 >> 6))] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TBL[usize::from(b2 & 0x3f)] as char
            } else {
                '='
            });
        }
        out
    }

    fn mini_tekken() -> Result<TekkenTokenizer, Box<dyn std::error::Error>> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "oxil_m5_lazy_grammar_test_{}_{}",
            std::process::id(),
            seq,
        ));
        std::fs::create_dir_all(&dir)?;
        let specials: Vec<Value> = (0u32..40u32)
            .map(|rank| {
                let s = match rank {
                    1 => "<s>",
                    2 => "</s>",
                    9 => "[TOOL_CALLS]",
                    32 => "[ARGS]",
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    _ => "<sp>",
                };
                json!({"rank": rank, "token_str": s, "is_control": true})
            })
            .collect();
        let mut vocab: Vec<Value> = (0u8..128u8)
            .map(|b| json!({"rank": u32::from(b), "token_bytes": b64_bytes(&[b])}))
            .collect();
        // Add multi-byte tokens matching the exact Issue #88 signature (`"path"`, `:"`, `/Users/a`).
        let extras: &[&[u8]] = &[b"read", b"grep", b"{\"path\"", b":\"", b"/Users/a\"", b"}"];
        for (idx, bytes) in extras.iter().enumerate() {
            vocab.push(json!({
                "rank": 128 + idx,
                "token_bytes": b64_bytes(bytes),
            }));
        }
        let cfg = json!({
            "config": {
                "pattern": ".",
                "num_vocab_tokens": 40 + vocab.len(),
                "default_vocab_size": 40 + vocab.len(),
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
    fn lazy_grammar_ignores_think_and_blocks_issue_88_missing_colon()
    -> Result<(), Box<dyn std::error::Error>> {
        let tok = mini_tekken()?;
        let mut dec = Mistral5LazyToolDecoder::new(&tok, vec!["read".into(), "grep".into()])
            .ok_or("expected lazy decoder")?;
        // 1. Inside [THINK], even [TOOL_CALLS] (id 9) must NOT activate the grammar.
        dec.observe_unconstrained(&tok, 34); // [THINK]
        dec.observe_unconstrained(&tok, 9); // [TOOL_CALLS] inside think
        assert!(!dec.is_active());
        dec.observe_unconstrained(&tok, 35); // [/THINK]
        dec.observe_unconstrained(&tok, 40 + u32::from(b'h')); // prose
        assert!(!dec.is_active());

        // 2. Outside [THINK], [TOOL_CALLS] activates strict tool-call grammar.
        dec.observe_unconstrained(&tok, 9);
        assert!(dec.is_active());

        let tok_read = 40 + 128; // "read"
        let tok_path_key = 40 + 130; // {"path"
        let tok_colon_quote = 40 + 131; // :"
        let tok_slash_path = 40 + 132; // /Users/a"
        let tok_close = 40 + 133; // }
        let tok_bad_x = 40 + u32::from(b'x');

        // Undeclared tool start 'x' rejected; declared "read" accepted.
        assert!(!dec.accepts_token(&tok, tok_bad_x));
        assert!(dec.accepts_token(&tok, tok_read));
        dec.advance_active(&tok, tok_read);
        assert!(dec.accepts_token(&tok, 32)); // [ARGS]
        dec.advance_active(&tok, 32);
        assert!(dec.accepts_token(&tok, tok_path_key));
        dec.advance_active(&tok, tok_path_key);

        // Exact Issue #88 trap: model prefers `/Users/a"` over `:"` after `{"path"`.
        assert!(!dec.accepts_token(&tok, tok_slash_path));
        assert!(dec.accepts_token(&tok, tok_colon_quote));

        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[tok_slash_path as usize] = 50.0; // invalid missing `:"` has highest raw logit!
        logits[tok_colon_quote as usize] = 12.0; // valid `:"`
        let sample = Mistral5SampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 42,
        };
        let mut rng = SplitMix64::new(42);
        let picked = dec.select_next_token(&tok, &logits, sample, &mut rng, 100);
        assert_eq!(picked, tok_colon_quote);

        // Now `/Users/a"` and `}` complete the JSON object; EOS is rejected before `}` and allowed after.
        assert!(!dec.accepts_token(&tok, 2)); // EOS before closing quote/brace
        assert!(dec.accepts_token(&tok, tok_slash_path));
        dec.advance_active(&tok, tok_slash_path);
        assert!(!dec.accepts_token(&tok, 2)); // EOS before `}`
        assert!(dec.accepts_token(&tok, tok_close));
        dec.advance_active(&tok, tok_close);
        assert!(dec.accepts_token(&tok, 2)); // EOS valid now
        assert!(dec.accepts_token(&tok, 9)); // Chained [TOOL_CALLS] valid now
        dec.advance_active(&tok, 9);
        assert!(dec.accepts_token(&tok, 40 + 129)); // "grep"
        Ok(())
    }
}
