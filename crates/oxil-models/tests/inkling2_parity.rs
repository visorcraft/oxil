#![allow(
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::unreadable_literal,
    clippy::map_unwrap_or,
    clippy::too_many_lines
)]
//! Reference parity tests against the local OMLX Inkling 2 implementation.

use std::path::PathBuf;

use oxil_models::inkling2::Inkling2Model;

fn load_ref(path: &str) -> serde_json::Value {
    let raw = std::fs::read_to_string(path).expect("reference JSON readable");
    serde_json::from_str(&raw).expect("reference JSON valid")
}

#[test]
#[ignore = "requires the local OMLX reference JSON and Inkling 2 Mini checkpoint"]
fn inkling2_matches_omlx_short_prompt() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    );
    let ref_path = std::env::var("INKLING2_REFERENCE_JSON")
        .unwrap_or_else(|_| "/tmp/inkling2-ref.json".to_owned());
    let reference = load_ref(&ref_path);
    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .ok_or("missing tokens")?
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
        .collect();
    let model = Inkling2Model::load(&model_dir)?;
    let mut cache = model.new_cache()?;
    let (logits, trace) = model.forward_ids_trace(&tokens, &mut cache)?;
    let all_logits = logits.to_vec_f32()?;
    let vocab = all_logits.len() / tokens.len();
    let logits_vals = all_logits[(tokens.len() - 1) * vocab..].to_vec();
    let ref_logits: Vec<f32> = reference["logits_last"]
        .as_array()
        .ok_or("missing logits_last")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();
    assert_eq!(logits_vals.len(), ref_logits.len());
    let mut max_diff = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut our_argmax = 0usize;
    let mut our_max = f32::NEG_INFINITY;
    for (i, (&a, &b)) in logits_vals.iter().zip(ref_logits.iter()).enumerate() {
        let d = (a - b).abs();
        max_diff = max_diff.max(d);
        sum_sq += f64::from(d) * f64::from(d);
        if a > our_max {
            our_max = a;
            our_argmax = i;
        }
    }
    let rmse = (sum_sq / logits_vals.len() as f64).sqrt();
    let ref_argmax = usize::try_from(reference["logits_argmax"].as_u64().unwrap_or(0))?;
    println!(
        "logits max_diff={max_diff:.6} rmse={rmse:.6} our_argmax={our_argmax} ref_argmax={ref_argmax}"
    );
    assert_eq!(our_argmax, ref_argmax, "greedy argmax must match");
    assert!(max_diff <= 0.75, "logit max diff {max_diff} too large");
    assert!(rmse <= 0.2, "logit rmse {rmse} too large");

    let ref_trace = reference["visit_trace"].as_array().ok_or("missing trace")?;
    assert_eq!(trace.len(), ref_trace.len());
    let mut worst_trace = 0.0f32;
    for (visit, ((idx, tensor), ref_entry)) in trace.iter().zip(ref_trace.iter()).enumerate() {
        let ref_idx = ref_entry["idx"].as_u64().unwrap_or(u64::MAX) as usize;
        assert_eq!(*idx, ref_idx, "visit {visit} layer index");
        let shape = tensor.shape();
        let last = tensor.shape()[1] - 1;
        let vals = tensor.to_vec_f32()?;
        let off = last * shape[2];
        let ours = &vals[off..off + 8];
        let theirs: Vec<f32> = ref_entry["last_first8"]
            .as_array()
            .ok_or("missing last_first8")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();
        for (&a, &b) in ours.iter().zip(theirs.iter()) {
            let d = (a - b).abs();
            worst_trace = worst_trace.max(d);
            assert!(
                d <= 0.75,
                "visit {visit} (layer {idx}) first8 diff {d} (ours={a}, ref={b})"
            );
        }
        let ref_norm = ref_entry["last_norm"].as_f64().unwrap_or(0.0) as f32;
        let norm = vals[off..off + shape[2]]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        let rel = (norm - ref_norm).abs() / ref_norm.max(1.0);
        assert!(
            rel <= 0.1,
            "visit {visit} (layer {idx}) norm rel diff {rel} (ours={norm}, ref={ref_norm})"
        );
    }
    println!("trace worst_first8_diff={worst_trace:.6}");

    let ref_cache = reference["cache_summary"]
        .as_array()
        .ok_or("missing cache")?;
    assert_eq!(cache.visits.len(), ref_cache.len());
    for (visit, (ours, ref_entry)) in cache.visits.iter().zip(ref_cache.iter()).enumerate() {
        for (slot, conv) in ours.conv.iter().enumerate() {
            let ref_conv = &ref_entry["conv"][slot];
            let ref_shape: Vec<usize> = ref_conv["shape"]
                .as_array()
                .ok_or("missing conv shape")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            assert_eq!(
                conv.shape(),
                ref_shape,
                "visit {visit} conv slot {slot} shape"
            );
            let ref_l2 = ref_conv["l2"].as_f64().unwrap_or(0.0) as f32;
            let vals = conv.to_vec_f32()?;
            let l2 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
            let rel = (l2 - ref_l2).abs() / ref_l2.max(1.0);
            assert!(
                rel <= 0.1,
                "visit {visit} conv slot {slot} l2 rel {rel} (ours={l2}, ref={ref_l2})"
            );
        }
        if let Some(keys) = ours.keys.as_ref() {
            let ref_shape: Vec<usize> = ref_entry["keys"]["shape"]
                .as_array()
                .ok_or("missing key shape")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            assert_eq!(keys.shape(), ref_shape, "visit {visit} key shape");
            let ref_l2 = ref_entry["keys"]["l2"].as_f64().unwrap_or(0.0) as f32;
            let vals = keys.to_vec_f32()?;
            let l2 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
            let rel = (l2 - ref_l2).abs() / ref_l2.max(1.0);
            assert!(
                rel <= 0.1,
                "visit {visit} key l2 rel {rel} (ours={l2}, ref={ref_l2})"
            );
        }
    }

    let steps = reference["greedy_ids"].as_array().map_or(0, Vec::len);
    if steps > 0 {
        let ref_greedy: Vec<u32> = reference["greedy_ids"]
            .as_array()
            .ok_or("missing greedy_ids")?
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
            .collect();
        let mut greedy = Vec::with_capacity(steps);
        let mut tok = our_argmax as u32;
        greedy.push(tok);
        for _ in 1..steps {
            let l = model.last_token_logits(&[tok], &mut cache)?;
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, &v) in l.iter().enumerate() {
                if v > best.1 {
                    best = (i, v);
                }
            }
            tok = u32::try_from(best.0)?;
            greedy.push(tok);
        }
        assert_eq!(greedy, ref_greedy, "greedy continuation must match");
    }
    Ok(())
}

#[test]
#[ignore = "requires a long-window OMLX reference JSON and Inkling 2 Mini checkpoint"]
fn inkling2_matches_omlx_long_window() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    );
    let ref_path = std::env::var("INKLING2_LONG_REFERENCE_JSON")
        .unwrap_or_else(|_| "/tmp/inkling2-long-ref.json".to_owned());
    let reference = load_ref(&ref_path);
    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .ok_or("missing tokens")?
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
        .collect();
    let model = Inkling2Model::load(&model_dir)?;
    let mut cache = model.new_cache()?;
    let mut last_hidden = None;
    for chunk in tokens.chunks(512) {
        last_hidden = Some(model.forward_hidden_ids(chunk, &mut cache)?);
    }
    let hidden = last_hidden.ok_or("empty tokens")?;
    let logits = model.logits_from_last_hidden(&hidden)?;
    let vals = logits.to_vec_f32()?;
    let ref_logits: Vec<f32> = reference["logits_last"]
        .as_array()
        .ok_or("missing logits_last")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();
    let mut max_diff = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut our_argmax = 0usize;
    let mut our_max = f32::NEG_INFINITY;
    for (i, (&a, &b)) in vals.iter().zip(ref_logits.iter()).enumerate() {
        let d = (a - b).abs();
        max_diff = max_diff.max(d);
        sum_sq += f64::from(d) * f64::from(d);
        if a > our_max {
            our_max = a;
            our_argmax = i;
        }
    }
    let rmse = (sum_sq / vals.len() as f64).sqrt();
    let ref_argmax = usize::try_from(reference["logits_argmax"].as_u64().unwrap_or(0))?;
    println!(
        "long tokens={} logits max_diff={max_diff:.6} rmse={rmse:.6} argmax={our_argmax}/{ref_argmax}",
        tokens.len()
    );
    assert_eq!(our_argmax, ref_argmax, "long greedy argmax must match");
    assert!(max_diff <= 2.5, "long logit max diff {max_diff} too large");
    assert!(rmse <= 0.5, "long logit rmse {rmse} too large");
    let ref_greedy: Vec<u32> = reference["greedy_ids"]
        .as_array()
        .ok_or("missing greedy_ids")?
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
        .collect();
    if !ref_greedy.is_empty() {
        let mut greedy = Vec::with_capacity(ref_greedy.len());
        let mut tok = u32::try_from(our_argmax)?;
        greedy.push(tok);
        for _ in 1..ref_greedy.len() {
            let l = model.last_token_logits(&[tok], &mut cache)?;
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, &v) in l.iter().enumerate() {
                if v > best.1 {
                    best = (i, v);
                }
            }
            tok = u32::try_from(best.0)?;
            greedy.push(tok);
        }
        assert_eq!(greedy, ref_greedy, "long greedy continuation must match");
    }
    Ok(())
}

#[test]
#[ignore = "requires a >8192-token OMLX reference JSON and Inkling 2 Mini checkpoint"]
fn inkling2_matches_omlx_log_scaling_boundary() -> Result<(), Box<dyn std::error::Error>> {
    let model_dir = std::env::var("INKLING2_MODEL_DIR").map_or_else(
        |_| {
            PathBuf::from(
                "/Users/e/.t3/projects/kernel-playground/runs/inkling/omlx-home/models/ink-4bit",
            )
        },
        PathBuf::from,
    );
    let ref_path = std::env::var("INKLING2_BOUNDARY_REFERENCE_JSON")
        .unwrap_or_else(|_| "/tmp/inkling2-boundary-ref.json".to_owned());
    let reference = load_ref(&ref_path);
    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .ok_or("missing tokens")?
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
        .collect();
    let model = Inkling2Model::load(&model_dir)?;
    let mut cache = model.new_cache()?;
    let mut last_hidden = None;
    for chunk in tokens.chunks(512) {
        last_hidden = Some(model.forward_hidden_ids(chunk, &mut cache)?);
    }
    let hidden = last_hidden.ok_or("empty tokens")?;
    let logits = model.logits_from_last_hidden(&hidden)?;
    let vals = logits.to_vec_f32()?;
    let ref_logits: Vec<f32> = reference["logits_last"]
        .as_array()
        .ok_or("missing logits_last")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();
    let mut max_diff = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut our_argmax = 0usize;
    let mut our_max = f32::NEG_INFINITY;
    for (i, (&a, &b)) in vals.iter().zip(ref_logits.iter()).enumerate() {
        let d = (a - b).abs();
        max_diff = max_diff.max(d);
        sum_sq += f64::from(d) * f64::from(d);
        if a > our_max {
            our_max = a;
            our_argmax = i;
        }
    }
    let rmse = (sum_sq / vals.len() as f64).sqrt();
    let ref_argmax = usize::try_from(reference["logits_argmax"].as_u64().unwrap_or(0))?;
    println!(
        "boundary tokens={} logits max_diff={max_diff:.6} rmse={rmse:.6} argmax={our_argmax}/{ref_argmax}",
        tokens.len()
    );
    assert_eq!(our_argmax, ref_argmax, "boundary greedy argmax must match");
    assert!(
        max_diff <= 2.5,
        "boundary logit max diff {max_diff} too large"
    );
    assert!(rmse <= 0.6, "boundary logit rmse {rmse} too large");
    Ok(())
}
