//! Cache snapshot/restore and continuation smoke tests for Inkling 2.

use std::path::PathBuf;

use oxil_models::inkling2::Inkling2Model;

fn model_dir() -> PathBuf {
    std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    )
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    u32::try_from(best.0).unwrap_or(0)
}

#[test]
#[ignore = "requires the local Inkling 2 Mini checkpoint"]
fn snapshot_restore_matches_continuation() -> Result<(), Box<dyn std::error::Error>> {
    let model = Inkling2Model::load(&model_dir())?;
    let prompt = [
        199_998_u32,
        200_000,
        199_998,
        200_000,
        199_998,
        200_000,
        199_998,
        200_000,
    ];
    let mut cache = model.new_cache()?;
    let _ = model.forward_hidden_ids(&prompt, &mut cache)?;
    assert_eq!(cache.seq_len(), prompt.len());
    assert_eq!(cache.visits.len(), 48);
    assert!(cache.visits[0].keys.is_some());
    assert!(cache.loop_messages.iter().all(Option::is_none));
    let snapshot = cache.snapshot();

    let logits_a = model.last_token_logits(&[150_409], &mut cache)?;
    let arg_a = argmax(&logits_a);
    assert_eq!(cache.seq_len(), prompt.len() + 1);
    // A decode step populates the per-visit loop message bank.
    assert!(cache.loop_messages.iter().any(Option::is_some));

    cache.restore(&snapshot);
    assert_eq!(cache.seq_len(), prompt.len());
    let logits_a2 = model.last_token_logits(&[150_409], &mut cache)?;
    let mut max_diff = 0.0f32;
    for (&x, &y) in logits_a.iter().zip(logits_a2.iter()) {
        max_diff = max_diff.max((x - y).abs());
    }
    assert!(max_diff <= 1e-5, "snapshot restore drift {max_diff}");
    assert_eq!(argmax(&logits_a2), arg_a);

    cache.restore(&snapshot);
    let logits_b = model.last_token_logits(&[220], &mut cache)?;
    let mut fresh = model.new_cache()?;
    let _ = model.forward_hidden_ids(&prompt, &mut fresh)?;
    let logits_b_fresh = model.last_token_logits(&[220], &mut fresh)?;
    let mut max_diff_b = 0.0f32;
    for (&x, &y) in logits_b.iter().zip(logits_b_fresh.iter()) {
        max_diff_b = max_diff_b.max((x - y).abs());
    }
    assert!(
        max_diff_b <= 1e-5,
        "restored continuation drift {max_diff_b}"
    );
    Ok(())
}

/// Varied ids, so that rows read in the wrong order change the logits.
fn token(i: usize) -> u32 {
    1_000 + u32::try_from((i * 7_919) % 50_000).unwrap_or(0)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Decodes past the sliding window with and without a live snapshot (in-place
/// ring writes vs copy-on-write), then rewinds and appends a second turn.
#[test]
#[ignore = "requires the local Inkling 2 Mini checkpoint"]
fn full_window_ring_survives_snapshots_and_second_turn() -> Result<(), Box<dyn std::error::Error>> {
    const STEPS: usize = 6;
    let model = Inkling2Model::load(&model_dir())?;
    let start = model.config().sliding_window_size + 2;
    let ids: Vec<u32> = (0..start + STEPS + 8).map(token).collect();
    let (prompt, rest) = ids.split_at(start);
    let (decoded, turn2) = rest.split_at(STEPS);

    let mut owned = model.new_cache()?;
    let _ = model.forward_hidden_ids(prompt, &mut owned)?;
    let mut shared = model.new_cache()?;
    let _ = model.forward_hidden_ids(prompt, &mut shared)?;
    for (step, id) in decoded.iter().enumerate() {
        let expected = model.last_token_logits(&[*id], &mut owned)?;
        let snapshot = shared.snapshot();
        let first = model.last_token_logits(&[*id], &mut shared)?;
        let drift = max_diff(&expected, &first);
        assert!(drift <= 1e-5, "step {step}: copy-on-write drift {drift}");
        shared.restore(&snapshot);
        let replay = model.last_token_logits(&[*id], &mut shared)?;
        let drift = max_diff(&expected, &replay);
        assert!(
            drift <= 1e-5,
            "step {step}: snapshot was modified, drift {drift}"
        );
    }
    // The first step compacts the oversized prefill cache; later ones rotate it.
    let direct = oxil_backend::oxil_metal::inkling::direct_enabled();
    let rotated = owned.visits.iter().any(|v| v.ring_start == STEPS - 1);
    assert_eq!(rotated, direct, "only direct decode should rotate the ring");

    // Prefill chunking alone causes some drift, so use it as the baseline.
    let second = model.last_token_logits(turn2, &mut owned)?;
    assert!(owned.visits.iter().all(|v| v.ring_start == 0));
    let mut fresh = model.new_cache()?;
    let expected = model.last_token_logits(&ids, &mut fresh)?;
    let mut split = model.new_cache()?;
    let _ = model.forward_hidden_ids(&ids[..start + STEPS], &mut split)?;
    let baseline = max_diff(&expected, &model.last_token_logits(turn2, &mut split)?);
    let drift = max_diff(&expected, &second);
    assert!(
        drift <= baseline * 1.5 + 1e-3,
        "second-turn drift {drift}, chunking baseline {baseline}"
    );
    Ok(())
}
