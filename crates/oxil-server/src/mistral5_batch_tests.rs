use super::*;

fn mk_stream(
    slot: u32,
    sample: Mistral5SampleParams,
    max_tokens: usize,
) -> (
    ActiveBatchStream<u32>,
    mpsc::UnboundedReceiver<M5StreamEvent>,
) {
    let (event_tx, event_rx) = mpsc::unbounded_channel();
    let st = ActiveBatchStream {
        slot,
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
        rng: SplitMix64::new(42),
        think_guard: M5ThinkBudgetGuard::with_enabled(34, 35, 2, max_tokens, true),
        generated_count: 0,
        stats: Mistral5DecodeStats::default(),
        prefill: M5PrefillReport::default(),
        prefill_checkpoint: None,
        mtp: M5BatchMtpState::new(3),
        decode_start: Instant::now(),
    };
    (st, event_rx)
}

fn mk_job(prompt_len: usize) -> M5BatchJob {
    let (event_tx, _rx) = mpsc::unbounded_channel();
    let prepared = M5PreparedPrompt {
        prompt_ids: vec![1u32; prompt_len],
        img_token_id: 10,
        mm_embeds_bf16: Vec::new(),
        media_spans: Vec::new(),
    };
    M5BatchJob {
        prepared,
        max_tokens: 64,
        sample: Mistral5SampleParams::default(),
        constraint: None,
        lazy_grammar: None,
        cancel: CancellationToken::new(),
        event_tx,
    }
}

#[test]
fn solo_fast_lane_unblocks_tiny_side_call_ahead_of_huge_cold_prefill_only() {
    let mut q = VecDeque::from([mk_job(21_230), mk_job(451)]);
    assert_eq!(
        pop_solo_fast_lane(&mut q, 8).map(|j| j.prepared.prompt_ids.len()),
        Some(451)
    );
    assert_eq!(q.len(), 1);
    let mut swarm_short = VecDeque::from([mk_job(200), mk_job(200), mk_job(200), mk_job(200)]);
    assert!(pop_solo_fast_lane(&mut swarm_short, 8).is_none());
    let mut swarm_long = VecDeque::from([mk_job(16_000), mk_job(16_000)]);
    assert!(pop_solo_fast_lane(&mut swarm_long, 8).is_none());
    let mut solo_cap = VecDeque::from([mk_job(200), mk_job(300)]);
    assert_eq!(
        pop_solo_fast_lane(&mut solo_cap, 1).map(|j| j.prepared.prompt_ids.len()),
        Some(200)
    );
}

#[test]
fn batch_step_row_cursor_survives_early_eos_removal_without_shifting() {
    let greedy = Mistral5SampleParams::default();
    let sampled = Mistral5SampleParams {
        temperature: 0.1,
        top_k: 1,
        ..Mistral5SampleParams::default()
    };
    let (s0, mut rx0) = mk_stream(1, greedy, 8);
    let (s1, mut rx1) = mk_stream(2, greedy, 8);
    let (s2, mut rx2) = mk_stream(3, sampled, 8);
    let mut active = vec![s0, s1, s2];
    let mut committed = Vec::new();

    // Row 0 emits EOS (2), Row 1 emits 41 (greedy), Row 2 has peak logit at token 3.
    let argmax = [2u32, 41u32, 99u32];
    let vocab = 4usize;
    let logits = vec![
        0.0, 0.0, 10.0, 0.0, // row 0 -> EOS
        0.0, 10.0, 0.0, 0.0, // row 1 -> ignored (greedy uses argmax=41)
        0.0, 0.0, 0.0, 20.0, // row 2 -> sampled top_k=1 must pick token 3!
    ];
    apply_batch_step_outputs(
        &mut active,
        None,
        &argmax,
        &logits,
        true,
        vocab,
        2,
        12.5,
        &mut |slot, _, _, _| committed.push(slot),
    );

    assert_eq!(committed, vec![1]);
    assert_eq!(active.len(), 2);
    assert_eq!(active[0].slot, 2);
    assert_eq!(active[0].next_input_token, 41);
    assert_eq!(active[1].slot, 3);
    assert_eq!(active[1].next_input_token, 3);

    assert!(matches!(rx0.try_recv(), Ok(M5StreamEvent::Token(2))));
    assert!(matches!(rx0.try_recv(), Ok(M5StreamEvent::Done { .. })));
    assert!(matches!(rx1.try_recv(), Ok(M5StreamEvent::Token(41))));
    assert!(rx1.try_recv().is_err());
    assert!(matches!(rx2.try_recv(), Ok(M5StreamEvent::Token(3))));
    assert!(rx2.try_recv().is_err());
}
