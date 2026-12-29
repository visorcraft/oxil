//! Unit and Direct Metal parity tests for `Lightning MTP` speculative decoding.

use std::collections::HashSet;

use oxil_backend::TokenId;

use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::fitq_native_e2e_tests::build_native_fitq_qwen4;
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};
use crate::qwen4::{Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking, ResolvedVisionMode};

#[test]
#[allow(clippy::cast_precision_loss)]
fn leviathan_rejection_sampling_preserves_exact_target_distribution() {
    let cfg = MtpSampleConfig {
        temperature: 0.7,
        top_p: 1.0,
        top_k: 0,
        seed: Some(12345),
        presence_penalty: 0.0,
    };
    let target_logits = [2.2_f32, 1.5, 0.4, -0.3, 1.1];
    let draft_logits = [1.4_f32, 2.3, 0.9, 0.2, 0.1];
    let p = SparseDist::from_logits(&target_logits, cfg);
    let q = SparseDist::from_logits(&draft_logits, cfg);

    let mut rng = SplitMixRng::from_seed(cfg.seed);
    let mut counts = [0u64; 5];
    let draws = 200_000u64;
    for _ in 0..draws {
        let d = q.sample(&mut rng);
        let out = if rng.next_unit() * q.prob(d).max(1e-12) <= p.prob(d) {
            d
        } else {
            p.sample_residual(&q, &mut rng)
        };
        counts[usize::try_from(out).unwrap_or(0)] += 1;
    }
    let mut tvd = 0.0_f64;
    for (i, &c) in counts.iter().enumerate() {
        let emp = (c as f64) / (draws as f64);
        tvd += (emp - p.prob(u32::try_from(i).unwrap_or(0))).abs();
    }
    tvd *= 0.5;
    assert!(
        tvd < 0.005,
        "stochastic MTP marginal diverged from exact target: TVD={tvd:.5}"
    );
}

#[test]
fn presence_penalty_subtracts_once_for_base_and_speculative_prefix_tokens() {
    let cfg = MtpSampleConfig {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(7),
        presence_penalty: 1.5,
    };
    let logits = [3.0_f32, 2.5, 2.0];
    let seen = HashSet::from([0u32]);
    let r0 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[]);
    assert!(r0.prob(1) > r0.prob(2) && r0.prob(2) > r0.prob(0));
    let r1 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(1)]);
    assert!(r1.prob(2) > r1.prob(0) && r1.prob(0) > r1.prob(1));
    let dup = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(0)]);
    assert!((dup.prob(0) - r0.prob(0)).abs() < 1e-12);
}

#[test]
fn greedy_presence_penalty_produces_exact_point_mass_penalized_argmax() {
    let cfg = MtpSampleConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(1),
        presence_penalty: 1.5,
    };
    assert!(cfg.is_greedy());
    let logits = [3.0_f32, 2.5, 2.5];
    let seen = HashSet::from([0u32]);
    let r0 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[]);
    assert!((r0.prob(1) - 1.0).abs() < 1e-12);
    assert_eq!(r0.prob(0), 0.0);
    assert_eq!(r0.prob(2), 0.0);
    let r1 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(1)]);
    assert!((r1.prob(2) - 1.0).abs() < 1e-12);
}

#[test]
fn mtp_remaining_one_direct_metal_matches_baseline_greedy_and_sampled()
-> Result<(), Box<dyn std::error::Error>> {
    let _lock = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = oxil_backend::require_metal_backend!();
    let dir = std::env::temp_dir().join(format!("oxil_mtp_rem1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    build_native_fitq_qwen4(&dir, false, false)?;
    let opts = Qwen4LoadOptions {
        ple_backing: ResolvedPleBacking::Ram,
        vision_mode: ResolvedVisionMode::Off,
        ..Qwen4LoadOptions::default()
    };
    let (model, maybe_mtp) = Qwen4MoeModel::load_with_options_and_mtp(&dir, opts, true)?;
    let mtp = maybe_mtp.ok_or("expected bundled MTP draft model")?;
    let prompt = [TokenId(3), TokenId(7), TokenId(11), TokenId(19)];

    // Baseline: single-token Direct Metal greedy decode for 6 new tokens.
    let mut c_ref = Qwen4Cache::new_with_kv_mode(model.config(), KvQuantMode::Bf16);
    let (h_ref, _) = model.forward_hidden(&backend, &prompt, &mut c_ref, 0)?;
    let l0 = model.logits_for_last_token(&backend, &h_ref)?;
    let first_tok = TokenId(u32::try_from(backend.argmax_last_token(&l0)?)?);
    let mut ref_toks = vec![first_tok];
    let mut cur = first_tok;
    for _ in 0..6 {
        let lg = model.forward(&backend, &[cur], &mut c_ref)?;
        cur = TokenId(u32::try_from(backend.argmax_last_token(&lg)?)?);
        ref_toks.push(cur);
    }

    // MTP greedy streaming with max_new_tokens = 1 (immediate remaining == 1) and = 5,
    // plus a follow-up step proving `target_cache` & `mtp_state.tail_hidden` stay exact.
    for &steps in &[1usize, 5usize] {
        let mut c_mtp = Qwen4Cache::new_with_kv_mode(model.config(), KvQuantMode::Bf16);
        let (h_p, _) = model.forward_hidden(&backend, &prompt, &mut c_mtp, 0)?;
        let mut mtp_state = HotMtpState::new(KvQuantMode::Bf16);
        mtp_state.ingest_prefill_substep(&mtp, &model, &backend, &h_p, &prompt)?;
        let tail_h = mtp_state.tail_hidden.clone().ok_or("missing tail_hidden")?;
        let mut committed = prompt.to_vec();
        let mut got = vec![first_tok];
        let out = mtp.decode_greedy_streaming_yieldable(
            &model,
            &backend,
            &mut c_mtp,
            &mut mtp_state,
            first_tok,
            tail_h,
            steps,
            1,
            &mut committed,
            |t| {
                got.push(t);
                true
            },
            || false,
        )?;
        assert!(model.direct_metal_ready());
        assert_eq!(out.stats.generated_tokens, steps);
        assert_eq!(got, ref_toks[..=steps]);
        assert_eq!(c_mtp.offset(), prompt.len() + steps);
        assert_eq!(committed.len(), prompt.len() + steps);
        assert!(mtp_state.tail_hidden.is_some());

        // Verify next-token continuation matches baseline bit-for-bit after remaining == 1!
        let follow_lg = model.forward(&backend, &[out.next_input_token], &mut c_mtp)?;
        let follow_tok = TokenId(u32::try_from(backend.argmax_last_token(&follow_lg)?)?);
        assert_eq!(follow_tok, ref_toks[steps + 1]);
    }

    // Sampled MTP streaming with max_new_tokens = 1 (exercises direct logits + commit).
    let mut c_s = Qwen4Cache::new_with_kv_mode(model.config(), KvQuantMode::Bf16);
    let (h_s, _) = model.forward_hidden(&backend, &prompt, &mut c_s, 0)?;
    let mut ms_s = HotMtpState::new(KvQuantMode::Bf16);
    ms_s.ingest_prefill_substep(&mtp, &model, &backend, &h_s, &prompt)?;
    let tail_s = ms_s.tail_hidden.clone().ok_or("missing tail_hidden")?;
    let mut committed_s = prompt.to_vec();
    let mut got_s = vec![first_tok];
    let cfg = MtpSampleConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(42),
        presence_penalty: 0.0,
    };
    let out_s = mtp.decode_sampled_streaming_yieldable(
        &model,
        &backend,
        &mut c_s,
        &mut ms_s,
        first_tok,
        tail_s,
        1,
        cfg,
        &mut committed_s,
        |t| {
            got_s.push(t);
            true
        },
        || false,
    )?;
    assert_eq!(out_s.stats.generated_tokens, 1);
    assert_eq!(got_s, ref_toks[..=1]);
    assert_eq!(c_s.offset(), prompt.len() + 1);
    assert!(ms_s.tail_hidden.is_some());

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
