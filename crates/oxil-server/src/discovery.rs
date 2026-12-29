//! Checkpoint, `DFlash2` drafter, and `NVMe` SSD cache discovery helpers for `oxil-server`.

use std::net::IpAddr;
use std::path::{Path, PathBuf};

use oxil_models::{ModelArchitecture, ModelConfig, discover_model_dirs};

/// Expands a leading `~/` against `HOME`.
#[must_use]
pub fn expand_tilde(path: &Path) -> PathBuf {
    if let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}

/// Returns `true` when `host` resolves to loopback (`localhost`, `127.0.0.1`, `::1`).
#[must_use]
pub fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Returns `HOME` as a `PathBuf` when non-empty.
#[must_use]
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Returns `true` if `dir` contains at least one `.safetensors` file.
#[must_use]
pub fn has_safetensors_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    })
}

/// Returns `true` if `dir` contains at least one `.fitq` file.
#[must_use]
pub fn has_fitq_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
    })
}

/// Guards against scanning broad system roots when searching sibling directories.
#[must_use]
pub fn is_broad_or_system_dir(dir: &Path, home: Option<&Path>) -> bool {
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    for sys in [
        "/",
        "/Users",
        "/Volumes",
        "/tmp",
        "/private",
        "/private/tmp",
        "/var",
        "/private/var",
    ] {
        let sc = std::fs::canonicalize(sys).unwrap_or_else(|_| PathBuf::from(sys));
        if canon == sc {
            return true;
        }
    }
    if let Some(h) = home {
        let hc = std::fs::canonicalize(h).unwrap_or_else(|_| h.to_path_buf());
        if canon == hc || canon == hc.join("Library") {
            return true;
        }
    }
    false
}

/// Resolves a `Qwen4` checkpoint directory or `.gguf` shard under `root`.
pub fn resolve_checkpoint_dir(root: &Path) -> Result<PathBuf, String> {
    if oxil_models::is_qwen4_gguf(root) {
        return Ok(root.to_path_buf());
    }
    let (effective_root, is_direct_fitq) = oxil_models::split_fitq_file_path(root);
    if is_direct_fitq && !root.is_file() {
        return Err(format!(
            "FITQ checkpoint file not found: {}",
            root.display()
        ));
    }
    if effective_root.join("config.json").is_file() {
        let cfg = ModelConfig::from_dir(effective_root)
            .map_err(|e| format!("invalid checkpoint at {}: {e}", effective_root.display()))?;
        return match cfg.architecture {
            ModelArchitecture::Qwen4Moe(_) | ModelArchitecture::Inkling2Loop(_) => {
                Ok(if is_direct_fitq {
                    root.to_path_buf()
                } else {
                    effective_root.to_path_buf()
                })
            }
            ModelArchitecture::Unsupported { model_type } => Err(format!(
                "unsupported architecture `{model_type}` at {}. Supported: `qwen4_moe`, `qwen4_exp`, `inkling2`, `inkling2_loop`, `mistral5`, and Universal Metal 4 (`gemma4`, `muse_glimmer`, `llama`, `qwen3`, `gemma3`).",
                effective_root.display()
            )),
        };
    }
    let mut skipped = Vec::new();
    let mut inkling_fallback = None;
    for dir in discover_model_dirs(root) {
        if let Ok(cfg) = ModelConfig::from_dir(&dir) {
            match cfg.architecture {
                ModelArchitecture::Qwen4Moe(_) => {
                    return Ok(dir);
                }
                ModelArchitecture::Inkling2Loop(_) => {
                    if inkling_fallback.is_none() {
                        inkling_fallback = Some(dir);
                    }
                }
                ModelArchitecture::Unsupported { model_type } => {
                    skipped.push(format!("{} ({model_type})", cfg.model_id));
                }
            }
        }
    }
    if let Some(dir) = inkling_fallback {
        return Ok(dir);
    }
    let skipped_note = if skipped.is_empty() {
        String::new()
    } else {
        format!(" Found non-Qwen4 models: {}.", skipped.join(", "))
    };
    Err(format!(
        "no `qwen4_moe` checkpoint found under {}.{} Download one via `oxil models pull swift-qwen4` and pass `--model-dir <path>`.",
        root.display(),
        skipped_note
    ))
}

fn is_valid_dflash_checkpoint(
    dir: &Path,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
    max_block_size: Option<usize>,
) -> bool {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() || !has_safetensors_file(dir) {
        return false;
    }
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(df_cfg) = val.get("dflash_config") else {
        return false;
    };
    if let Some(max_b) = max_block_size {
        let block_size = df_cfg
            .get("block_size")
            .or_else(|| val.get("block_size"))
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(8);
        if !(2..=max_b).contains(&block_size) {
            return false;
        }
    }
    if let (Some(exp_h), Some(got_h)) = (
        expected_hidden,
        val.get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
    ) && got_h != exp_h
    {
        return false;
    }
    if let (Some(exp_v), Some(got_v)) = (
        expected_vocab,
        val.get("vocab_size")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
    ) && got_v != exp_v
    {
        return false;
    }
    true
}

fn scan_dflash_dirs(
    dir: &Path,
    depth: usize,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
    max_block_size: Option<usize>,
    out: &mut Vec<PathBuf>,
) {
    if is_valid_dflash_checkpoint(dir, expected_hidden, expected_vocab, max_block_size) {
        out.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_dflash_dirs(
                &path,
                depth - 1,
                expected_hidden,
                expected_vocab,
                max_block_size,
                out,
            );
        }
    }
}

/// Resolves `DFlash2` draft directory: explicit `--dflash-dir`, or auto-discovered compatible
/// companion near `model_ckpt` / standard model roots unless `--no-dflash` is set.
#[must_use]
pub fn resolve_dflash_dir(
    cli_dir: Option<&Path>,
    no_dflash: bool,
    model_ckpt: &Path,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
    max_block_size: Option<usize>,
    home: Option<&Path>,
) -> Option<(PathBuf, bool)> {
    if no_dflash {
        return None;
    }
    if let Some(dir) = cli_dir {
        return Some((expand_tilde(dir), false));
    }
    let raw_ckpt = oxil_models::split_fitq_file_path(model_ckpt).0;
    let raw_ckpt = if raw_ckpt.is_file() {
        raw_ckpt.parent().unwrap_or(raw_ckpt)
    } else {
        raw_ckpt
    };
    let ckpt_dir = std::fs::canonicalize(raw_ckpt).unwrap_or_else(|_| {
        if raw_ckpt.is_relative() {
            std::env::current_dir()
                .map_or_else(|_| raw_ckpt.to_path_buf(), |cwd| cwd.join(raw_ckpt))
        } else {
            raw_ckpt.to_path_buf()
        }
    });
    let mut roots: Vec<(PathBuf, usize)> = Vec::new();
    if let Some(parent) = ckpt_dir.parent().filter(|p| !p.as_os_str().is_empty())
        && !is_broad_or_system_dir(parent, home)
    {
        roots.push((parent.to_path_buf(), 2));
        let is_std_root = home.is_some_and(|h| {
            let pc = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            let m1 = std::fs::canonicalize(h.join("models")).unwrap_or_else(|_| h.join("models"));
            let m2 = std::fs::canonicalize(h.join(".lmstudio").join("models"))
                .unwrap_or_else(|_| h.join(".lmstudio").join("models"));
            pc == m1 || pc == m2
        });
        if !is_std_root
            && let Some(grandparent) = parent.parent().filter(|p| !p.as_os_str().is_empty())
            && !is_broad_or_system_dir(grandparent, home)
        {
            roots.push((grandparent.to_path_buf(), 2));
        }
    }
    if let Some(h) = home {
        roots.push((h.join("models"), 3));
        roots.push((h.join(".lmstudio").join("models"), 3));
    }
    let mut scanned_depth: Vec<(PathBuf, usize)> = Vec::new();
    for (root, depth) in roots {
        if !root.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&root).unwrap_or(root);
        if scanned_depth
            .iter()
            .any(|(seen, d)| seen == &canon && *d >= depth)
        {
            continue;
        }
        scanned_depth.push((canon.clone(), depth));
        let mut found = Vec::new();
        scan_dflash_dirs(
            &canon,
            depth,
            expected_hidden,
            expected_vocab,
            max_block_size,
            &mut found,
        );
        found.sort();
        if let Some(first) = found.into_iter().next() {
            return Some((first, true));
        }
    }
    None
}

/// Resolves the `HYPIC` tiered `NVMe` SSD cache directory, defaulting to `~/.cache/oxil-hypic`
/// unless `--no-ssd-cache` is passed. Returns `(path, is_default)`.
#[must_use]
pub fn resolve_ssd_cache_dir(
    cli_dir: Option<&Path>,
    no_ssd_cache: bool,
    home: Option<&Path>,
) -> Option<(PathBuf, bool)> {
    if no_ssd_cache {
        return None;
    }
    if let Some(dir) = cli_dir {
        return Some((expand_tilde(dir), false));
    }
    home.map(|h| (h.join(".cache").join("oxil-hypic"), true))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_default_and_opt_out_ssd_cache_dir() {
        let home = PathBuf::from("/tmp/oxil-fake-home");
        assert_eq!(
            resolve_ssd_cache_dir(None, false, Some(&home)),
            Some((home.join(".cache").join("oxil-hypic"), true))
        );
        assert_eq!(resolve_ssd_cache_dir(None, true, Some(&home)), None);
        let custom = PathBuf::from("/tmp/custom-cache");
        assert_eq!(
            resolve_ssd_cache_dir(Some(&custom), false, Some(&home)),
            Some((custom, false))
        );
    }

    #[test]
    fn auto_discovers_dflash_sibling_and_honors_no_dflash() {
        let root =
            std::env::temp_dir().join(format!("oxil_server_dflash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models_root = root.join("models");
        let model_dir = models_root
            .join("ukisai")
            .join("Swift-Qwen4-35B-A3B-MLX-4bit");
        let df_dir = models_root.join("RadixArk").join("Qwen4-35B-A3B-Dflash2");
        let wrong_df = models_root.join("Other").join("Qwen3-8B-Dflash2");
        let fake_named = models_root.join("Fake").join("Qwen4-dflash-base-model");
        assert!(std::fs::create_dir_all(&model_dir).is_ok());
        assert!(std::fs::create_dir_all(&df_dir).is_ok());
        assert!(std::fs::create_dir_all(&wrong_df).is_ok());
        assert!(std::fs::create_dir_all(&fake_named).is_ok());
        assert!(
            std::fs::write(
                df_dir.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":2048,"vocab_size":248320,"dflash_config":{"block_size":8}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(df_dir.join("model.safetensors"), b"stub").is_ok());
        assert!(
            std::fs::write(
                wrong_df.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":4096,"vocab_size":151936,"dflash_config":{"block_size":8}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(wrong_df.join("model.safetensors"), b"stub").is_ok());
        assert!(
            std::fs::write(
                fake_named.join("config.json"),
                r#"{"model_type":"qwen4_moe"}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(fake_named.join("model.safetensors"), b"stub").is_ok());

        let block16_df = models_root.join("Glimmer").join("Muse-Glimmer-Dflash2");
        assert!(std::fs::create_dir_all(&block16_df).is_ok());
        assert!(
            std::fs::write(
                block16_df.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":2048,"vocab_size":248320,"dflash_config":{"block_size":16}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(block16_df.join("model.safetensors"), b"stub").is_ok());

        let found = resolve_dflash_dir(
            None,
            false,
            &model_dir,
            Some(2048),
            Some(248_320),
            Some(8),
            None,
        );
        assert!(found.as_ref().is_some_and(|(_, auto)| *auto));
        let found_canon = found.map(|(p, _)| std::fs::canonicalize(&p).unwrap_or(p));
        let df_canon = std::fs::canonicalize(&df_dir).unwrap_or(df_dir.clone());
        assert_eq!(found_canon, Some(df_canon));

        // Issue #64: Qwen4 (`max_block_size = Some(8)`) must skip `block_size: 16` drafters,
        // while Universal (`max_block_size = Some(16)`) accepts them.
        assert_eq!(
            resolve_dflash_dir(
                None,
                false,
                &block16_df.join("sibling"),
                Some(2048),
                Some(248_320),
                Some(8),
                None,
            ),
            None
        );
        assert!(
            resolve_dflash_dir(
                None,
                false,
                &block16_df.join("sibling"),
                Some(2048),
                Some(248_320),
                Some(16),
                None,
            )
            .is_some()
        );

        assert_eq!(
            resolve_dflash_dir(
                None,
                false,
                &model_dir,
                Some(9999),
                Some(248_320),
                Some(8),
                None
            ),
            None
        );
        assert_eq!(
            resolve_dflash_dir(
                None,
                true,
                &model_dir,
                Some(2048),
                Some(248_320),
                Some(8),
                None
            ),
            None
        );
        assert!(is_broad_or_system_dir(Path::new("/"), None));
        assert!(is_broad_or_system_dir(Path::new("/tmp"), None));
        assert!(is_broad_or_system_dir(&root, Some(&root)));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_checkpoint_dir_prefers_qwen4_over_inkling_in_mixed_root() {
        let root =
            std::env::temp_dir().join(format!("oxil_mixed_root_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ink = root.join("00-Inkling-2-Mini");
        let q4 = root.join("zz-Swift-Qwen4");
        assert!(std::fs::create_dir_all(&ink).is_ok());
        assert!(std::fs::create_dir_all(&q4).is_ok());
        let ink_cfg = r#"{"model_type":"inkling2","text_config":{"hidden_size":64,"num_hidden_layers":1,"vocab_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"swa_num_attention_heads":4,"swa_num_key_value_heads":2,"swa_head_dim":16,"sliding_window_size":16,"d_rel":4,"rel_extent":16,"sconv_kernel_size":4,"intermediate_size":32,"n_routed_experts":32,"num_experts_per_tok":4,"route_scale":4.0,"qk_l2_clip_threshold":22.6,"rel_l2_clip_threshold":8.0,"n_layers_per_attn_res_block":1,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"final_logit_softcapping":30.0}}"#;
        let q4_cfg = r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":1,"layer_types":["full_attention"],"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"num_experts":128,"num_experts_per_tok":8,"max_position_embeddings":32768,"vocab_size":1000}}"#;
        assert!(std::fs::write(ink.join("config.json"), ink_cfg).is_ok());
        assert!(std::fs::write(q4.join("config.json"), q4_cfg).is_ok());

        let resolved = resolve_checkpoint_dir(&root);
        assert_eq!(resolved.as_deref(), Ok(q4.as_path()));

        // When only Inkling exists under the root, fallback selects it cleanly.
        let _ = std::fs::remove_dir_all(&q4);
        assert_eq!(resolve_checkpoint_dir(&root).as_deref(), Ok(ink.as_path()));
        let _ = std::fs::remove_dir_all(&root);
    }
}
