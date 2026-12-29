//! Streaming per-shard LoRA checkpoint merger (`oxil merge`) and content-addressed runtime cache.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ModelError;
use crate::config::QuantizationMap;
use crate::lora::config::{LoraAdapterConfig, collect_lora_pairs, open_adapter_catalog};
use crate::lora::quant::{
    AffineMergeInput, OwnedTensor, decode_dense_f32, merge_affine_2d, merge_dense_2d,
    normalize_lora_ab,
};
use crate::safetensors_catalog::{SafetensorsCatalog, ShardLayout, TensorMeta};

/// Options for offline or cached LoRA checkpoint merging.
#[derive(Debug, Clone)]
pub struct LoraMergeOpts {
    /// Base MLX / safetensors checkpoint directory.
    pub base_dir: PathBuf,
    /// LoRA adapter directory or `.safetensors` file.
    pub adapter_path: PathBuf,
    /// Destination directory for the merged checkpoint.
    pub output_dir: PathBuf,
    /// Extra scalar multiplier applied to the adapter delta (`0.0` = byte-exact pass-through).
    pub scale: f32,
}

/// Provenance manifest written as `oxil-zap-manifest.json` inside every merged checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraZapManifest {
    /// Manifest format version.
    pub format: String,
    /// OXIL crate version that performed the merge.
    pub oxil_version: String,
    /// Base checkpoint path.
    pub base_dir: String,
    /// Adapter path.
    pub adapter_path: String,
    /// User-supplied scale factor.
    pub scale: f32,
    /// Deterministic content fingerprint (used by `--adapter` runtime cache).
    pub fingerprint: String,
    /// Number of base modules modified by LoRA deltas.
    pub merged_modules: usize,
    /// Number of untouched tensors copied verbatim.
    pub passthrough_tensors: usize,
    /// Number of newly synthesized `.biases` tensors (for symmetric base modules).
    pub synthesized_biases: usize,
    /// Wall-clock merge duration in milliseconds.
    pub elapsed_ms: f64,
}

/// Summary report returned by [`merge_lora_checkpoint`].
#[derive(Debug, Clone, Serialize)]
pub struct LoraMergeReport {
    /// Output directory containing the merged checkpoint.
    pub output_dir: PathBuf,
    /// Written provenance manifest.
    pub manifest: LoraZapManifest,
}

enum ShardEntry<'a> {
    Borrowed {
        dtype_name: &'a str,
        shape: &'a [usize],
        bytes: &'a [u8],
    },
    Owned(OwnedTensor),
}

impl ShardEntry<'_> {
    fn dtype_name(&self) -> &str {
        match self {
            Self::Borrowed { dtype_name, .. } => dtype_name,
            Self::Owned(t) => &t.dtype_name,
        }
    }
    fn shape(&self) -> &[usize] {
        match self {
            Self::Borrowed { shape, .. } => shape,
            Self::Owned(t) => &t.shape,
        }
    }
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed { bytes, .. } => bytes,
            Self::Owned(t) => &t.bytes,
        }
    }
}

fn write_safetensors_shard(
    path: &Path,
    entries: &BTreeMap<String, ShardEntry<'_>>,
) -> Result<(), ModelError> {
    let mut header = serde_json::Map::with_capacity(entries.len() + 1);
    let mut offset = 0usize;
    for (name, entry) in entries {
        let len = entry.bytes().len();
        let end = offset + len;
        let mut obj = serde_json::Map::new();
        obj.insert(
            "dtype".to_owned(),
            Value::String(entry.dtype_name().to_owned()),
        );
        obj.insert("shape".to_owned(), serde_json::json!(entry.shape()));
        obj.insert("data_offsets".to_owned(), serde_json::json!([offset, end]));
        header.insert(name.clone(), Value::Object(obj));
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let tmp = path.with_extension("safetensors.tmp");
    let file = File::create(&tmp).map_err(|source| ModelError::ConfigIo {
        path: tmp.clone(),
        source,
    })?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|_| ModelError::InvalidShape("header length overflow".into()))?;
    writer
        .write_all(&header_len.to_le_bytes())
        .and_then(|()| writer.write_all(&header_bytes))
        .map_err(|source| ModelError::ConfigIo {
            path: tmp.clone(),
            source,
        })?;
    for entry in entries.values() {
        writer
            .write_all(entry.bytes())
            .map_err(|source| ModelError::ConfigIo {
                path: tmp.clone(),
                source,
            })?;
    }
    writer.flush().map_err(|source| ModelError::ConfigIo {
        path: tmp.clone(),
        source,
    })?;
    drop(writer);
    fs::rename(&tmp, path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })
}

fn load_quant_map(base_dir: &Path) -> Result<QuantizationMap, ModelError> {
    let cfg_path = base_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(QuantizationMap::default());
    }
    let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
        path: cfg_path,
        source,
    })?;
    let val: Value = serde_json::from_str(&raw)?;
    Ok(QuantizationMap::from_config_value(&val))
}

fn copy_metadata_files(base_dir: &Path, output_dir: &Path) -> Result<(), ModelError> {
    for entry in fs::read_dir(base_dir)
        .map_err(|source| ModelError::ConfigIo {
            path: base_dir.to_path_buf(),
            source,
        })?
        .flatten()
    {
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.ends_with(".safetensors")
            || name_str == "model.safetensors.index.json"
            || name_str == "oxil-zap-manifest.json"
        {
            continue;
        }
        let dst = output_dir.join(&name);
        fs::copy(&src, &dst).map_err(|source| ModelError::ConfigIo { path: dst, source })?;
    }
    Ok(())
}

fn tensor_slice<'a>(cat: &'a SafetensorsCatalog, shard_idx: usize, meta: &TensorMeta) -> &'a [u8] {
    &cat.shards[shard_idx].file_bytes()[meta.file_start..meta.file_end]
}

fn compute_fingerprint(
    base_dir: &Path,
    adapter_path: &Path,
    scale: f32,
) -> Result<String, ModelError> {
    let mut hasher = blake3::Hasher::new();
    let canon_base = fs::canonicalize(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
    hasher.update(canon_base.to_string_lossy().as_bytes());
    hasher.update(&scale.to_le_bytes());
    if let Ok(cfg) = fs::read(base_dir.join("config.json")) {
        hasher.update(&cfg);
    }
    let mut adapter_files = Vec::new();
    if adapter_path.is_file() {
        adapter_files.push(adapter_path.to_path_buf());
        if let Some(p) = adapter_path.parent().map(|d| d.join("adapter_config.json"))
            && p.is_file()
        {
            adapter_files.push(p);
        }
    } else if adapter_path.is_dir() {
        for e in fs::read_dir(adapter_path)
            .map_err(|source| ModelError::ConfigIo {
                path: adapter_path.to_path_buf(),
                source,
            })?
            .flatten()
        {
            let p = e.path();
            if p.is_file() {
                adapter_files.push(p);
            }
        }
    }
    adapter_files.sort();
    for f in adapter_files {
        let meta = fs::metadata(&f).map_err(|source| ModelError::ConfigIo {
            path: f.clone(),
            source,
        })?;
        hasher.update(
            f.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .as_bytes(),
        );
        hasher.update(&meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified().and_then(|t| {
            t.duration_since(UNIX_EPOCH)
                .map_err(|e| std::io::Error::other(e.to_string()))
        }) {
            hasher.update(&mtime.as_secs().to_le_bytes());
            hasher.update(&mtime.subsec_nanos().to_le_bytes());
        }
        // Hash small config/metadata files directly; hash first+last 64 KiB of large adapter weights.
        let bytes = fs::read(&f).map_err(|source| ModelError::ConfigIo { path: f, source })?;
        if bytes.len() <= 256 * 1024 {
            hasher.update(&bytes);
        } else {
            hasher.update(&bytes[..65_536]);
            hasher.update(&bytes[bytes.len() - 65_536..]);
        }
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Merges a LoRA adapter (`adapter_path`) into a base safetensors checkpoint (`base_dir`) and
/// writes a complete, serve-ready checkpoint to `output_dir` plus `oxil-zap-manifest.json`.
#[allow(clippy::too_many_lines)]
pub fn merge_lora_checkpoint(opts: &LoraMergeOpts) -> Result<LoraMergeReport, ModelError> {
    let t0 = Instant::now();
    fs::create_dir_all(&opts.output_dir).map_err(|source| ModelError::ConfigIo {
        path: opts.output_dir.clone(),
        source,
    })?;

    let base_cat = SafetensorsCatalog::open(
        &opts.base_dir,
        ShardLayout {
            index_names: &["model.safetensors.index.json"],
            prefer_single: true,
        },
    )?;
    let (adapter_cat, _) = open_adapter_catalog(&opts.adapter_path)?;
    let adapter_cfg = LoraAdapterConfig::load_optional(&opts.adapter_path)?;
    let quant_map = load_quant_map(&opts.base_dir)?;
    let filter_file = opts
        .adapter_path
        .is_file()
        .then_some(opts.adapter_path.as_path());
    let pairs = collect_lora_pairs(&adapter_cat, &base_cat, filter_file)?;
    let fingerprint = compute_fingerprint(&opts.base_dir, &opts.adapter_path, opts.scale)?;

    let zero_delta = opts.scale == 0.0;
    // Map each base module -> pair + target shard (always `.weight`'s shard so shard-split
    // scales/biases are reunited coherently with `.weight`!).
    let mut pair_by_weight_key: HashMap<String, usize> = HashMap::with_capacity(pairs.len());
    let mut superseded_keys: HashSet<String> = HashSet::new();

    if !zero_delta {
        for (idx, p) in pairs.iter().enumerate() {
            let w_key = format!("{}.weight", p.base_module);
            if base_cat.get(&w_key).is_none() {
                return Err(ModelError::MissingWeight(w_key));
            }
            pair_by_weight_key.insert(w_key, idx);
            let s_key = format!("{}.scales", p.base_module);
            let b_key = format!("{}.biases", p.base_module);
            if base_cat.get(&s_key).is_some() {
                superseded_keys.insert(s_key);
                superseded_keys.insert(b_key);
            }
        }
    }

    let mut per_shard_names: Vec<Vec<String>> = vec![Vec::new(); base_cat.shards.len()];
    for (name, shard_idx, _) in base_cat.tensors() {
        per_shard_names[shard_idx].push(name.to_owned());
    }
    for names in &mut per_shard_names {
        names.sort();
    }

    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut merged_modules = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut synthesized_biases = 0usize;

    for (shard_idx, shard_path) in base_cat.shard_paths.iter().enumerate() {
        let shard_name = shard_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ModelError::InvalidShape("invalid shard name".into()))?
            .to_owned();
        let mut out_entries: BTreeMap<String, ShardEntry<'_>> = BTreeMap::new();

        for name in &per_shard_names[shard_idx] {
            if superseded_keys.contains(name) {
                continue;
            }
            let Some((_, w_meta)) = base_cat.get(name) else {
                continue;
            };
            if let Some(&pair_idx) = pair_by_weight_key.get(name) {
                let pair = &pairs[pair_idx];
                let (a_si, a_meta) = adapter_cat
                    .get(&pair.a_key)
                    .ok_or_else(|| ModelError::MissingWeight(pair.a_key.clone()))?;
                let (b_si, b_meta) = adapter_cat
                    .get(&pair.b_key)
                    .ok_or_else(|| ModelError::MissingWeight(pair.b_key.clone()))?;
                let a_dt = a_meta
                    .dtype
                    .ok_or_else(|| ModelError::UnsupportedFormat(a_meta.dtype_name.clone()))?;
                let b_dt = b_meta
                    .dtype
                    .ok_or_else(|| ModelError::UnsupportedFormat(b_meta.dtype_name.clone()))?;
                let a_f32 = decode_dense_f32(
                    tensor_slice(&adapter_cat, a_si, a_meta),
                    a_dt,
                    &a_meta.shape,
                )?;
                let b_f32 = decode_dense_f32(
                    tensor_slice(&adapter_cat, b_si, b_meta),
                    b_dt,
                    &b_meta.shape,
                )?;

                let s_key = format!("{}.scales", pair.base_module);
                let b_key = format!("{}.biases", pair.base_module);
                if let Some((s_si, s_meta)) = base_cat.get(&s_key) {
                    let s_dt = s_meta
                        .dtype
                        .ok_or_else(|| ModelError::UnsupportedFormat(s_meta.dtype_name.clone()))?;
                    let (b_bytes, b_dt_opt) =
                        if let Some((bias_shard, bias_meta)) = base_cat.get(&b_key) {
                            (
                                Some(tensor_slice(&base_cat, bias_shard, bias_meta)),
                                bias_meta.dtype,
                            )
                        } else {
                            synthesized_biases += 1;
                            (None, None)
                        };
                    let qspec = quant_map.resolve(&pair.base_module);
                    let out_dim = w_meta.shape.first().copied().unwrap_or(0);
                    let packed_cols = w_meta.shape.get(1).copied().unwrap_or(0);
                    let n_groups = s_meta.shape.get(1).copied().unwrap_or(1).max(1);
                    let group_size = qspec.map_or(64usize, |q| usize::from(q.group_size));
                    let in_dim = n_groups * group_size;
                    let bits = qspec.map_or_else(
                        || (packed_cols * 32) / in_dim.max(1),
                        |q| usize::from(q.bits),
                    );
                    let (a_norm, b_norm, rank) = normalize_lora_ab(
                        &a_f32,
                        &a_meta.shape,
                        &b_f32,
                        &b_meta.shape,
                        out_dim,
                        in_dim,
                    )?;
                    let eff_scale =
                        adapter_cfg.effective_scale(&pair.adapter_module, rank, opts.scale);
                    let merged = merge_affine_2d(&AffineMergeInput {
                        w_bytes: tensor_slice(&base_cat, shard_idx, w_meta),
                        w_shape: &w_meta.shape,
                        s_bytes: tensor_slice(&base_cat, s_si, s_meta),
                        s_dt,
                        s_dtype_name: &s_meta.dtype_name,
                        b_bytes,
                        b_dt: b_dt_opt,
                        bits,
                        group_size,
                        a_r_in: &a_norm,
                        b_out_r: &b_norm,
                        rank,
                        eff_scale,
                    })?;
                    weight_map.insert(name.clone(), shard_name.clone());
                    weight_map.insert(s_key.clone(), shard_name.clone());
                    weight_map.insert(b_key.clone(), shard_name.clone());
                    out_entries.insert(name.clone(), ShardEntry::Owned(merged.weight));
                    out_entries.insert(s_key, ShardEntry::Owned(merged.scales));
                    out_entries.insert(b_key, ShardEntry::Owned(merged.biases));
                    merged_modules += 1;
                } else {
                    if w_meta.shape.len() != 2 {
                        return Err(ModelError::InvalidShape(format!(
                            "expected 2D dense weight for '{name}', got {:?}",
                            w_meta.shape
                        )));
                    }
                    let w_dt = w_meta
                        .dtype
                        .ok_or_else(|| ModelError::UnsupportedFormat(w_meta.dtype_name.clone()))?;
                    let (out_dim, in_dim) = (w_meta.shape[0], w_meta.shape[1]);
                    let (a_norm, b_norm, rank) = normalize_lora_ab(
                        &a_f32,
                        &a_meta.shape,
                        &b_f32,
                        &b_meta.shape,
                        out_dim,
                        in_dim,
                    )?;
                    let eff_scale =
                        adapter_cfg.effective_scale(&pair.adapter_module, rank, opts.scale);
                    let merged = merge_dense_2d(
                        tensor_slice(&base_cat, shard_idx, w_meta),
                        w_dt,
                        &w_meta.dtype_name,
                        out_dim,
                        in_dim,
                        &a_norm,
                        &b_norm,
                        rank,
                        eff_scale,
                    )?;
                    weight_map.insert(name.clone(), shard_name.clone());
                    out_entries.insert(name.clone(), ShardEntry::Owned(merged));
                    merged_modules += 1;
                }
            } else {
                weight_map.insert(name.clone(), shard_name.clone());
                out_entries.insert(
                    name.clone(),
                    ShardEntry::Borrowed {
                        dtype_name: &w_meta.dtype_name,
                        shape: &w_meta.shape,
                        bytes: tensor_slice(&base_cat, shard_idx, w_meta),
                    },
                );
                passthrough_tensors += 1;
            }
        }

        let dst_shard = opts.output_dir.join(&shard_name);
        write_safetensors_shard(&dst_shard, &out_entries)?;
    }

    copy_metadata_files(&opts.base_dir, &opts.output_dir)?;

    if base_cat.shards.len() > 1 || opts.base_dir.join("model.safetensors.index.json").is_file() {
        let index = serde_json::json!({
            "metadata": { "oxil_zap_merged": true },
            "weight_map": weight_map,
        });
        let idx_path = opts.output_dir.join("model.safetensors.index.json");
        fs::write(&idx_path, serde_json::to_vec_pretty(&index)?).map_err(|source| {
            ModelError::ConfigIo {
                path: idx_path,
                source,
            }
        })?;
    }

    let manifest = LoraZapManifest {
        format: "oxil-zap-v1".to_owned(),
        oxil_version: env!("CARGO_PKG_VERSION").to_owned(),
        base_dir: opts.base_dir.display().to_string(),
        adapter_path: opts.adapter_path.display().to_string(),
        scale: opts.scale,
        fingerprint,
        merged_modules,
        passthrough_tensors,
        synthesized_biases,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };
    let manifest_path = opts.output_dir.join("oxil-zap-manifest.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?).map_err(|source| {
        ModelError::ConfigIo {
            path: manifest_path,
            source,
        }
    })?;

    Ok(LoraMergeReport {
        output_dir: opts.output_dir.clone(),
        manifest,
    })
}

/// Resolves a runtime `--adapter <path>` against `base_dir` via a content-addressed merged cache.
///
/// Cache hits return immediately (`< 5 ms`, zero recomputation); cache misses stream-merge into a
/// staging directory and atomically move into `cache_root/<fingerprint16>/`.
pub fn resolve_runtime_adapter_dir(
    base_dir: &Path,
    adapter_path: &Path,
    scale: f32,
    cache_root: &Path,
) -> Result<(PathBuf, LoraZapManifest, bool), ModelError> {
    let fingerprint = compute_fingerprint(base_dir, adapter_path, scale)?;
    let short = &fingerprint[..16.min(fingerprint.len())];
    let target_dir = cache_root.join(short);
    let manifest_path = target_dir.join("oxil-zap-manifest.json");
    if manifest_path.is_file()
        && let Ok(raw) = fs::read_to_string(&manifest_path)
        && let Ok(manifest) = serde_json::from_str::<LoraZapManifest>(&raw)
        && manifest.fingerprint == fingerprint
    {
        return Ok((target_dir, manifest, true));
    }

    fs::create_dir_all(cache_root).map_err(|source| ModelError::ConfigIo {
        path: cache_root.to_path_buf(),
        source,
    })?;
    let stage = cache_root.join(format!(".tmp-{short}-{}", std::process::id()));
    if stage.exists() {
        let _ = fs::remove_dir_all(&stage);
    }
    let report = merge_lora_checkpoint(&LoraMergeOpts {
        base_dir: base_dir.to_path_buf(),
        adapter_path: adapter_path.to_path_buf(),
        output_dir: stage.clone(),
        scale,
    })?;
    if target_dir.exists() {
        let _ = fs::remove_dir_all(&target_dir);
    }
    fs::rename(&stage, &target_dir).map_err(|source| ModelError::ConfigIo {
        path: target_dir.clone(),
        source,
    })?;
    Ok((target_dir, report.manifest, false))
}
