//! PEFT & MLX LoRA `adapter_config.json` parsing and global base-checkpoint key mapping.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::ModelError;
use crate::safetensors_catalog::{SafetensorsCatalog, ShardLayout};

/// Parsed LoRA adapter configuration (PEFT or MLX `adapter_config.json`).
#[derive(Debug, Clone, Default)]
pub struct LoraAdapterConfig {
    /// Default LoRA rank `r` (falls back to tensor shape when omitted).
    pub rank: Option<usize>,
    /// PEFT `lora_alpha` (scaling is `lora_alpha / r`, or `lora_alpha / sqrt(r)` for rsLoRA).
    pub lora_alpha: Option<f32>,
    /// Explicit MLX `lora_parameters.scale` override (already divided by rank in MLX).
    pub explicit_scale: Option<f32>,
    /// Whether rank-stabilized LoRA (`alpha / sqrt(r)`) scaling is enabled.
    pub use_rslora: bool,
    /// Optional per-module rank overrides (`rank_pattern`).
    pub rank_pattern: HashMap<String, usize>,
    /// Optional per-module alpha overrides (`alpha_pattern`).
    pub alpha_pattern: HashMap<String, f32>,
}

#[derive(Deserialize)]
struct RawMlxLoraParams {
    rank: Option<usize>,
    scale: Option<f32>,
}

#[derive(Deserialize)]
struct RawAdapterConfig {
    r: Option<usize>,
    rank: Option<usize>,
    lora_alpha: Option<f32>,
    scale: Option<f32>,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    alpha_pattern: HashMap<String, f32>,
    lora_parameters: Option<RawMlxLoraParams>,
}

impl LoraAdapterConfig {
    /// Loads `adapter_config.json` from an adapter directory or sibling of an adapter file.
    pub fn load_optional(adapter_path: &Path) -> Result<Self, ModelError> {
        let dir = if adapter_path.is_dir() {
            adapter_path
        } else {
            adapter_path.parent().unwrap_or_else(|| Path::new("."))
        };
        let cfg_path = dir.join("adapter_config.json");
        if !cfg_path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
            path: cfg_path,
            source,
        })?;
        let parsed: RawAdapterConfig = serde_json::from_str(&raw)?;
        let mlx_rank = parsed.lora_parameters.as_ref().and_then(|p| p.rank);
        let mlx_scale = parsed.lora_parameters.as_ref().and_then(|p| p.scale);
        Ok(Self {
            rank: parsed.r.or(parsed.rank).or(mlx_rank),
            lora_alpha: parsed.lora_alpha,
            explicit_scale: parsed.scale.or(mlx_scale),
            use_rslora: parsed.use_rslora,
            rank_pattern: parsed.rank_pattern,
            alpha_pattern: parsed.alpha_pattern,
        })
    }

    /// Computes effective LoRA scaling factor (`adapter_scale * user_scale`) for a module.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn effective_scale(&self, module_key: &str, inferred_rank: usize, user_scale: f32) -> f32 {
        let rank = Self::match_pattern_usize(&self.rank_pattern, module_key)
            .or(self.rank)
            .unwrap_or(inferred_rank)
            .max(1);
        let alpha = Self::match_pattern_f32(&self.alpha_pattern, module_key).or(self.lora_alpha);
        let base_scale = if let Some(a) = alpha {
            if self.use_rslora {
                a / (rank as f32).sqrt()
            } else {
                a / (rank as f32)
            }
        } else {
            self.explicit_scale.unwrap_or(1.0)
        };
        base_scale * user_scale
    }

    fn match_pattern_usize(map: &HashMap<String, usize>, key: &str) -> Option<usize> {
        map.iter()
            .find(|(pat, _)| key.ends_with(pat.as_str()) || key == pat.as_str())
            .map(|(_, &v)| v)
    }

    fn match_pattern_f32(map: &HashMap<String, f32>, key: &str) -> Option<f32> {
        map.iter()
            .find(|(pat, _)| key.ends_with(pat.as_str()) || key == pat.as_str())
            .map(|(_, &v)| v)
    }
}

/// One resolved `(lora_A, lora_B)` adapter pair mapped onto a base checkpoint module prefix.
#[derive(Debug, Clone)]
pub struct LoraModulePair {
    /// Canonical base checkpoint module prefix (without `.weight`, e.g. `model.layers.0.self_attn.q_proj`).
    pub base_module: String,
    /// Original adapter module prefix (used for `rank_pattern`/`alpha_pattern` matching).
    pub adapter_module: String,
    /// Exact tensor name of `lora_A` inside the adapter safetensors catalog.
    pub a_key: String,
    /// Exact tensor name of `lora_B` inside the adapter safetensors catalog.
    pub b_key: String,
}

/// Opens an adapter path (either a directory containing `adapter_model.safetensors` /
/// `adapters.safetensors` or a direct `.safetensors` file) as a [`SafetensorsCatalog`].
pub(crate) fn open_adapter_catalog(
    adapter_path: &Path,
) -> Result<(SafetensorsCatalog, Vec<PathBuf>), ModelError> {
    if adapter_path.is_file() {
        let dir = adapter_path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = adapter_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ModelError::InvalidShape("invalid adapter filename".into()))?;
        let catalog = SafetensorsCatalog::open(
            dir,
            ShardLayout {
                index_names: &[],
                prefer_single: false,
            },
        )?;
        // Verify the requested file is in the catalog (handle single-file explicitly).
        if let Some(pos) = catalog
            .shard_paths
            .iter()
            .position(|p| p.file_name().and_then(|s| s.to_str()) == Some(file_name))
        {
            return Ok((
                catalog,
                vec![adapter_path.to_path_buf(); 1 + usize::from(pos == usize::MAX)],
            ));
        }
        return Err(ModelError::MissingWeight(format!(
            "adapter safetensors not readable: {}",
            adapter_path.display()
        )));
    }
    let catalog = SafetensorsCatalog::open(
        adapter_path,
        ShardLayout {
            index_names: &[
                "adapter_model.safetensors.index.json",
                "adapters.safetensors.index.json",
                "model.safetensors.index.json",
            ],
            prefer_single: false,
        },
    )?;
    let paths = catalog.shard_paths.clone();
    Ok((catalog, paths))
}

/// Parses `(module_prefix, is_b)` from either PEFT (`*.lora_A.weight`, `*.lora_A.default.weight`)
/// or MLX (`*.lora_a`, `*.lora_b`) adapter tensor names.
fn split_lora_tensor_key(name: &str) -> Option<(String, bool)> {
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_A.default.weight", false),
        (".lora_B.default.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_b));
        }
    }
    None
}

/// Resolves an adapter module prefix onto the matching base checkpoint module prefix in `base`.
///
/// Mirrors `oxil_zap` key-map resolution:
/// 1. Strip `base_model.model.` if present.
/// 2. Try direct match, `language_model.` / `model.` prefix variations, and
///    `model.language_model.X <-> language_model.model.X` swap.
/// 3. Unique-suffix fallback for bare names like `lm_head` or `embed_tokens`.
pub(crate) fn resolve_base_module(
    adapter_module: &str,
    base: &SafetensorsCatalog,
    all_base_modules: &[String],
) -> Result<String, ModelError> {
    let stripped = adapter_module
        .strip_prefix("base_model.model.")
        .or_else(|| adapter_module.strip_prefix("base_model."))
        .unwrap_or(adapter_module);

    let mut candidates = Vec::with_capacity(8);
    candidates.push(stripped.to_owned());
    if let Some(rest) = stripped.strip_prefix("model.language_model.") {
        candidates.push(format!("language_model.model.{rest}"));
        candidates.push(format!("language_model.{rest}"));
        candidates.push(format!("model.{rest}"));
    } else if let Some(rest) = stripped.strip_prefix("language_model.model.") {
        candidates.push(format!("model.language_model.{rest}"));
        candidates.push(format!("model.{rest}"));
    } else if let Some(rest) = stripped.strip_prefix("language_model.") {
        candidates.push(format!("model.{rest}"));
        candidates.push(rest.to_owned());
    } else if let Some(rest) = stripped.strip_prefix("model.") {
        candidates.push(format!("language_model.model.{rest}"));
        candidates.push(format!("model.language_model.{rest}"));
        candidates.push(rest.to_owned());
    } else {
        candidates.push(format!("model.{stripped}"));
        candidates.push(format!("language_model.model.{stripped}"));
        candidates.push(format!("language_model.{stripped}"));
    }

    for cand in &candidates {
        if base.get(&format!("{cand}.weight")).is_some() {
            return Ok(cand.clone());
        }
    }

    // Unique-suffix fallback (e.g., bare `lm_head` -> `language_model.lm_head`).
    let suffix = format!(".{stripped}");
    let mut suffix_matches: Vec<&str> = all_base_modules
        .iter()
        .filter(|m| m.ends_with(&suffix))
        .map(String::as_str)
        .collect();
    suffix_matches.sort_unstable();
    suffix_matches.dedup();
    if suffix_matches.len() == 1 {
        return Ok(suffix_matches[0].to_owned());
    }

    Err(ModelError::MissingWeight(format!(
        "LoRA adapter module '{adapter_module}' could not be mapped to any base checkpoint weight"
    )))
}

/// Extracts and maps every `(lora_A, lora_B)` pair in `adapter` onto `base`.
pub(crate) fn collect_lora_pairs(
    adapter: &SafetensorsCatalog,
    base: &SafetensorsCatalog,
    filter_file: Option<&Path>,
) -> Result<Vec<LoraModulePair>, ModelError> {
    let filter_name = filter_file
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str());
    let mut partial: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    for (name, shard_idx, _) in adapter.tensors() {
        if let Some(expected) = filter_name {
            let actual = adapter.shard_paths[shard_idx]
                .file_name()
                .and_then(|s| s.to_str());
            if actual != Some(expected) {
                continue;
            }
        }
        let Some((module, is_b)) = split_lora_tensor_key(name) else {
            continue;
        };
        let entry = partial.entry(module).or_insert((None, None));
        if is_b {
            entry.1 = Some(name.to_owned());
        } else {
            entry.0 = Some(name.to_owned());
        }
    }
    if partial.is_empty() {
        return Err(ModelError::InvalidShape(
            "no LoRA (lora_A/lora_B or lora_a/lora_b) tensor pairs found in adapter".into(),
        ));
    }

    let all_base_modules: Vec<String> = base
        .tensors()
        .filter_map(|(k, _, _)| k.strip_suffix(".weight").map(ToOwned::to_owned))
        .collect();

    let mut pairs = Vec::with_capacity(partial.len());
    for (adapter_module, (a_opt, b_opt)) in partial {
        let (Some(a_key), Some(b_key)) = (a_opt, b_opt) else {
            return Err(ModelError::MissingWeight(format!(
                "incomplete LoRA pair for module '{adapter_module}' (missing lora_A or lora_B)"
            )));
        };
        let base_module = resolve_base_module(&adapter_module, base, &all_base_modules)?;
        pairs.push(LoraModulePair {
            base_module,
            adapter_module,
            a_key,
            b_key,
        });
    }
    Ok(pairs)
}
