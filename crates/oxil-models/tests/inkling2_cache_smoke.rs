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
