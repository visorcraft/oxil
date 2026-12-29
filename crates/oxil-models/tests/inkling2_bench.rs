#![allow(clippy::cast_precision_loss)]
//! Local Inkling 2 performance smoke benchmark.

use oxil_backend::ComputeBackend;
use oxil_models::{Qwen4Tokenizer, inkling2::Inkling2Model};
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "requires the local Inkling 2 Mini checkpoint"]
fn inkling2_prefill_decode_timing() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    );
    let tokenizer = Qwen4Tokenizer::load(&dir)?;
    let mut tokens: Vec<u32> = Vec::new();
    for i in 0..128 {
        let text = format!(
            "In deployment study {i}, we measure memory bandwidth, scheduler overhead, and exact numerical parity. "
        );
        tokens.extend(
            tokenizer
                .encode_segment(&text, false)
                .into_iter()
                .map(|id| id.0),
        );
        if tokens.len() >= 768 {
            break;
        }
    }
    tokens.truncate(768);
    if tokens.len() < 768 {
        return Err("real-text tokenizer corpus produced fewer than 768 tokens".into());
    }
    let model = Inkling2Model::load(&dir)?;
    model.warmup()?;
    let backend = model.backend();
    let mut cache = model.new_cache()?;
    let t0 = Instant::now();
    let h = model.forward_hidden_ids(&tokens, &mut cache)?;
    backend.eval(&h)?;
    let prefill = t0.elapsed().as_secs_f64();
    println!(
        "prefill {} real-text tokens: {:.3}s ({:.1} tok/s)",
        tokens.len(),
        prefill,
        tokens.len() as f64 / prefill
    );
    let mut warm = cache.snapshot();
    let warm_logits = model.last_token_logits_tensor(&[220], &mut warm)?;
    backend.eval(&warm_logits)?;
    drop(warm_logits);
    drop(warm);
    let mut tok = 220u32;
    let direct_enabled = oxil_backend::oxil_metal::inkling::direct_enabled();
    let steps_before = oxil_backend::oxil_metal::inkling::direct_steps();
    let t1 = Instant::now();
    for _ in 0..32 {
        tok = model.last_token_argmax_mlx_qmv(&[tok], &mut cache)?;
    }
    let decode = t1.elapsed().as_secs_f64();
    let steps_after = oxil_backend::oxil_metal::inkling::direct_steps();
    println!(
        "decode 32 real-text: {:.3}s (actual={:.1} tok/s, omlx_report_equiv={:.1} tok/s, tpot={:.2}ms) last={tok} direct_enabled={direct_enabled} direct_steps={}",
        decode,
        32.0 / decode,
        32.0 / decode,
        decode * 1000.0 / 32.0,
        steps_after.saturating_sub(steps_before)
    );
    let mut warm2 = cache.snapshot();
    let wh = model.forward_hidden_ids(&[220], &mut warm2)?;
    backend.eval(&wh)?;
    let h_steps_before = oxil_backend::oxil_metal::inkling::direct_steps();
    let t2 = Instant::now();
    for _ in 0..32 {
        let h = model.forward_hidden_ids(&[220], &mut cache)?;
        backend.eval(&h)?;
    }
    let hd = t2.elapsed().as_secs_f64();
    let h_steps_after = oxil_backend::oxil_metal::inkling::direct_steps();
    println!(
        "hidden decode 32 real-text: {:.3}s (actual={:.1} tok/s, omlx_report_equiv={:.1} tok/s, tpot={:.2}ms) direct_steps={}",
        hd,
        32.0 / hd,
        32.0 / hd,
        hd * 1000.0 / 32.0,
        h_steps_after.saturating_sub(h_steps_before)
    );
    Ok(())
}
