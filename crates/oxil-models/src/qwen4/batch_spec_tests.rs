use super::*;

fn mk(eligible: bool, accept_ema: f32, remaining_tokens: usize) -> BatchSpecLaneBudgetInput {
    BatchSpecLaneBudgetInput {
        eligible,
        accept_ema,
        remaining_tokens,
    }
}

#[test]
fn budget_planner_respects_all_tiers_and_hard_32_row_cap() {
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 6.0, 64); 2], 16),
        vec![16, 16]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 4.0, 64); 2], 16),
        vec![8, 8]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 2.8, 64); 2], 16),
        vec![6, 6]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 1.8, 64); 2], 16),
        vec![4, 4]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 4.0, 64); 2], 8),
        vec![8, 8]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 3.5, 64); 4], 8),
        vec![8; 4]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 3.0, 64); 8], 8),
        vec![4; 8]
    );
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 2.5, 64); 16], 8),
        vec![2; 16]
    );
    let lanes20: Vec<_> = (0u16..20)
        .map(|i| mk(true, 1.5 + f32::from(i) * 0.1, 64))
        .collect();
    let p20 = plan_qwen4_batch_spec_lens(&lanes20, 8);
    assert_eq!(p20.iter().sum::<usize>(), 32);
    assert_eq!(p20.iter().filter(|&&l| l == 2).count(), 12);
    assert!(p20[8..].iter().all(|&l| l == 2));
    assert_eq!(
        plan_qwen4_batch_spec_lens(&[mk(true, 5.0, 64); 32], 8),
        vec![1; 32]
    );
}

#[test]
fn budget_planner_throttles_low_ema_ineligible_and_last_token_lanes() {
    let lanes = [
        mk(true, 4.0, 64),
        mk(true, 1.1, 64),
        mk(false, 4.0, 64),
        mk(true, 4.0, 1),
    ];
    assert_eq!(plan_qwen4_batch_spec_lens(&lanes, 8), vec![8, 1, 1, 1]);
}

#[test]
fn budget_planner_invariant_holds_for_every_batch_size_1_to_32() {
    for b in 1..=32 {
        let plan = plan_qwen4_batch_spec_lens(&vec![mk(true, 3.0, 128); b], 16);
        assert_eq!(plan.len(), b);
        assert!(plan.iter().sum::<usize>() <= QWEN4_BATCH_SPEC_MAX_ROWS);
        assert!(plan.iter().all(|&l| (1..=16).contains(&l)));
    }
}
