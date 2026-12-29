//! Confined bounded page, manifest, and `.raw` sidecar I/O helpers.

use std::fs;
use std::path::{Path, PathBuf};

use mongrelkv::{
    MAX_HYBRID_PAGE_BYTES, MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES, MemoryPageManifest,
    parse_manifest_json, read_bounded_regular_file, resolve_confined_path, sha256_hex,
};

use crate::OxilMongrelKvError;
use crate::policy::{MongrelKvServerConfig, eq_hex_ct};
use crate::request::MongrelKvPageSpec;

pub(crate) struct LoadedFileBundle {
    pub(crate) blob: Vec<u8>,
    pub(crate) blob_sha256: String,
    pub(crate) manifest: Option<MemoryPageManifest>,
    pub(crate) raw_sidecar: Option<Vec<u8>>,
}

pub(crate) fn load_file_bundle(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
) -> Result<LoadedFileBundle, OxilMongrelKvError> {
    if let Some(handle) = spec.page_handle() {
        let (blob, blob_sha256) = config.page_store().get(spec.tenant_id(), handle)?;
        return Ok(LoadedFileBundle {
            blob,
            blob_sha256,
            manifest: None,
            raw_sidecar: None,
        });
    }
    let page_path = resolve_confined_path(Path::new(spec.path()), config.allowed_dirs())?;
    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let blob = read_bounded_regular_file(&page_path, max_blob)?;
    let blob_sha256 = sha256_hex(&blob);

    let manifest_path = resolve_optional_manifest_path(config, spec, &page_path)?;
    let manifest = match manifest_path {
        Some(mp) => {
            let m_bytes = read_bounded_regular_file(&mp, MAX_MANIFEST_BYTES)?;
            let parsed = parse_manifest_json(&m_bytes)?;
            Some(parsed)
        }
        None => None,
    };

    let raw_sidecar = resolve_optional_raw_sidecar(config, spec, &page_path, manifest.as_ref())?;
    Ok(LoadedFileBundle {
        blob,
        blob_sha256,
        manifest,
        raw_sidecar,
    })
}

fn resolve_optional_manifest_path(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
    canonical_page_path: &Path,
) -> Result<Option<PathBuf>, OxilMongrelKvError> {
    if let Some(explicit) = spec.manifest_path() {
        return Ok(Some(resolve_confined_path(
            Path::new(explicit),
            config.allowed_dirs(),
        )?));
    }
    let mut candidates = Vec::with_capacity(2);
    let mut appended = canonical_page_path.as_os_str().to_os_string();
    appended.push(".manifest.json");
    candidates.push(PathBuf::from(appended));
    candidates.push(canonical_page_path.with_extension("manifest.json"));
    for cand in candidates {
        if fs::symlink_metadata(&cand).is_ok() {
            return Ok(Some(resolve_confined_path(&cand, config.allowed_dirs())?));
        }
    }
    Ok(None)
}

fn resolve_optional_raw_sidecar(
    config: &MongrelKvServerConfig,
    spec: &MongrelKvPageSpec,
    canonical_page_path: &Path,
    manifest: Option<&MemoryPageManifest>,
) -> Result<Option<Vec<u8>>, OxilMongrelKvError> {
    let max_raw = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    if let Some(explicit) = spec.raw_path() {
        let p = resolve_confined_path(Path::new(explicit), config.allowed_dirs())?;
        return Ok(Some(read_bounded_regular_file(&p, max_raw)?));
    }
    let needs_raw = manifest.is_some_and(|m| !m.content_hash.is_empty() || !m.checksum.is_empty());
    if !needs_raw {
        return Ok(None);
    }
    let cand = canonical_page_path.with_extension("raw");
    if fs::symlink_metadata(&cand).is_ok() {
        let p = resolve_confined_path(&cand, config.allowed_dirs())?;
        return Ok(Some(read_bounded_regular_file(&p, max_raw)?));
    }
    Ok(None)
}

pub(crate) fn check_request_sys_expectation(
    spec: &MongrelKvPageSpec,
    request_system_prompt_sha256: Option<&str>,
) -> Result<(), OxilMongrelKvError> {
    if let (Some(req_exp), Some(actual_sys)) = (
        spec.expected_system_prompt_sha256(),
        request_system_prompt_sha256,
    ) && !eq_hex_ct(req_exp, actual_sys)
    {
        return Err(OxilMongrelKvError::Security(
            "request expected_system_prompt_sha256 does not match actual request system prompt"
                .into(),
        ));
    }
    Ok(())
}

/// Transposes `[src_tokens, n_kv, head_dim]` into `[n_kv, dst_total_tokens, head_dim]`
/// starting at token slice `dst_t_offset`.
pub(crate) fn transpose_thd_into_htd(
    src_thd: &[f32],
    dst_htd: &mut [f32],
    src_tokens: usize,
    dst_total_tokens: usize,
    dst_t_offset: usize,
    n_kv: usize,
    hd: usize,
) {
    for t in 0..src_tokens {
        for h in 0..n_kv {
            let src_off = (t * n_kv + h) * hd;
            let dst_off = (h * dst_total_tokens + (dst_t_offset + t)) * hd;
            dst_htd[dst_off..dst_off + hd].copy_from_slice(&src_thd[src_off..src_off + hd]);
        }
    }
}
