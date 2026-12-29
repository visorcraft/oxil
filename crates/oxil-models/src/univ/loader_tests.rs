use super::*;

#[test]
fn resolves_nested_text_prefix_and_preserves_existing_precedence() -> Result<(), ModelError> {
    let keys = [
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
    ];
    let resolve = |names: &[&str]| text_prefix(|key| names.contains(&key));
    assert_eq!(resolve(&keys)?, "language_model.model");
    assert_eq!(resolve(&keys[1..])?, "model");
    assert_eq!(resolve(&keys[2..])?, "model.language_model");
    assert!(matches!(
        resolve(&["model.vision_tower.embed_tokens.weight"]),
        Err(ModelError::MissingWeight(_))
    ));
    Ok(())
}

#[test]
fn builds_univ_init_desc_for_local_glimmer_dflash_and_qwen3_if_present() -> Result<(), ModelError> {
    let Ok(home) = std::env::var("HOME") else {
        return Ok(());
    };
    let glimmer =
        std::path::PathBuf::from(&home).join("models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
    let dflash = std::path::PathBuf::from(&home)
        .join("models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
    if glimmer.is_dir() && dflash.is_dir() {
        let cfg = UniversalConfig::from_dir(&glimmer)?;
        let desc = build_univ_init_desc(&glimmer, &cfg, Some(&dflash), 1)?;
        assert_eq!(desc.num_layers, 52);
        assert_eq!(desc.hidden_size, 6656);
        assert_eq!(desc.intermediate_size, 19968);
        assert_eq!(desc.num_heads, 32);
        assert_eq!(desc.num_kv_heads, 2);
        assert!(desc.dflash.enabled);
        assert_eq!(desc.dflash.num_layers, 5);
        assert_eq!(desc.dflash.selector_rank, 256);
        assert!(desc.dflash.selector_hidden_proj.present);
        assert!(desc.dflash.selector_pred_cb.present);
        assert!(desc.dflash.selector_succ_cb.present);
        assert!(desc.layers[0].attn_gate_proj.present);
        assert!(desc.layers[0].is_sliding && desc.layers[0].has_rope);
        assert!(!desc.layers[3].is_sliding && !desc.layers[3].has_rope);
        // Vision-only shard 4 (3.5 GB) must be pruned so only 3 text + 1 draft shard remain.
        assert_eq!(desc.shard_paths.len(), 4);
    }
    let qwen3 = std::path::PathBuf::from(&home).join("models/mlx-community/Qwen3-4B-4bit");
    if qwen3.is_dir() {
        let cfg = UniversalConfig::from_dir(&qwen3)?;
        let desc = build_univ_init_desc(&qwen3, &cfg, None, 1)?;
        assert_eq!(desc.num_layers, 36);
        assert_eq!(desc.qk_norm_mode, 2);
        assert!(desc.layers[0].q_norm.present && desc.layers[0].k_norm.present);
    }
    Ok(())
}
