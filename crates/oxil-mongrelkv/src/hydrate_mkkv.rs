//! Sparse global-only and multi-scope `MKKV` v1/v2 hydration and FP64 RoPE rebasing.

use mongrelkv::{
    MkkvPage, MongrelKvScope, decode_mkkv_with_options, dequantize_mkkv_layer_to_f32,
    rebase_rope_keys_f32, try_compute_prefix_cache_isolation_salt, verify_page_security,
};

use crate::OxilMongrelKvError;
use crate::arch::UniversalTargetGeometry;
use crate::hydrate::{
    CacheIsolationToken, HydratedPrefixPlan, SparseMkkvHydration, SparseMkkvLayerHydration,
};
use crate::hydrate_io::{LoadedFileBundle, check_request_sys_expectation, transpose_thd_into_htd};
use crate::policy::MongrelKvServerConfig;
use crate::request::MongrelKvPageSpec;

pub(crate) fn hydrate_mkkv_pages(
    config: &MongrelKvServerConfig,
    target: &UniversalTargetGeometry,
    specs: &[MongrelKvPageSpec],
    bundles: &[LoadedFileBundle],
    request_system_prompt_sha256: Option<&str>,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    let mut decoded: Vec<(MkkvPage, i128)> = Vec::with_capacity(specs.len());
    let mut start_pos: Option<u32> = None;
    let mut cursor: u32 = 0;
    let mut total_tokens: u32 = 0;
    let mut expected_scope: Option<MongrelKvScope> = None;
    let mut expected_nkv: Option<u16> = None;
    let mut expected_layer_ids: Option<Vec<u16>> = None;
    let mut unpopulated_swa_layers: Vec<u16> = Vec::new();
    let expected_tenant = specs[0].tenant_id();

    for (idx, (spec, bundle)) in specs.iter().zip(bundles.iter()).enumerate() {
        if spec.tenant_id() != expected_tenant {
            return Err(OxilMongrelKvError::Security(format!(
                "composed MKKV page[{idx}] tenant_id disagrees with page[0]; cross-tenant page composition is forbidden"
            )));
        }
        check_request_sys_expectation(spec, request_system_prompt_sha256)?;
        let page = decode_mkkv_with_options(&bundle.blob, config.strict_bolt_geometry)?;
        let mut policy = config.build_page_policy(spec)?;
        if bundle.manifest.is_none() {
            policy.current_unix_ts = None;
        }
        verify_page_security(
            &bundle.blob,
            &policy,
            bundle.manifest.as_ref(),
            bundle.raw_sidecar.as_deref(),
            Some(&page),
            None,
            request_system_prompt_sha256,
            spec.expected_base_fingerprint(),
        )?;

        let pos_off = match (idx, spec.pos_offset()) {
            (0, Some(explicit)) => explicit,
            (0, None) => 0,
            (_, Some(explicit)) if explicit != cursor => {
                return Err(OxilMongrelKvError::Validation(format!(
                    "composed MKKV page[{idx}] pos_offset ({explicit}) must equal contiguous cursor ({cursor})"
                )));
            }
            (_, _) => cursor,
        };
        if idx == 0 {
            start_pos = Some(pos_off);
            cursor = pos_off;
        }
        if page.n_tokens == 0 {
            return Err(OxilMongrelKvError::Validation(
                "MKKV page has n_tokens == 0".into(),
            ));
        }
        if specs.len() > 1 && page.layers.iter().any(|l| !l.is_global) {
            return Err(OxilMongrelKvError::Validation(
                "multi-page MKKV stacking is forbidden when local SWA layers are present".into(),
            ));
        }
        let p_orig = bundle
            .manifest
            .as_ref()
            .and_then(|m| m.captured_token_origin)
            .unwrap_or(0);
        let delta_pos = i128::from(pos_off) - i128::from(p_orig);
        let swa_missing = target.validate_mkkv_page(&page, delta_pos)?;
        let mut sorted_ids: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
        sorted_ids.sort_unstable();
        if let Some(prev_scope) = expected_scope {
            if prev_scope != page.scope
                || expected_nkv != Some(page.n_kv_heads)
                || expected_layer_ids.as_deref() != Some(sorted_ids.as_slice())
            {
                return Err(OxilMongrelKvError::Validation(
                    "composed MKKV pages must share identical scope, n_kv_heads, and populated layer_ids"
                        .into(),
                ));
            }
        } else {
            expected_scope = Some(page.scope);
            expected_nkv = Some(page.n_kv_heads);
            expected_layer_ids = Some(sorted_ids);
            unpopulated_swa_layers = swa_missing;
        }
        cursor = cursor
            .checked_add(page.n_tokens)
            .ok_or_else(|| OxilMongrelKvError::Validation("MKKV token offset overflow".into()))?;
        total_tokens = total_tokens
            .checked_add(page.n_tokens)
            .ok_or_else(|| OxilMongrelKvError::Validation("MKKV total_tokens overflow".into()))?;
        if (cursor as usize) > config.max_total_tokens
            || (cursor as usize) > target.max_context_tokens
        {
            return Err(OxilMongrelKvError::Validation(format!(
                "MKKV composed end position ({cursor}) exceeds context/policy limit"
            )));
        }
        decoded.push((page, delta_pos));
    }

    let scope = expected_scope
        .ok_or_else(|| OxilMongrelKvError::InvalidRequest("no MKKV pages decoded".into()))?;
    let n_kv_heads = expected_nkv.unwrap_or(0);
    let n_layers = decoded[0].0.layers.len();
    let mut hydrated_layers = Vec::with_capacity(n_layers);

    for l_idx in 0..n_layers {
        let meta = &decoded[0].0.layers[l_idx];
        let hd = usize::from(meta.head_dim);
        let n_kv = usize::from(n_kv_heads);
        let total_t = total_tokens as usize;
        let total_elems = n_kv
            .checked_mul(total_t)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                OxilMongrelKvError::Validation("MKKV hydrated tensor overflow".into())
            })?;
        let mut k_htd = vec![0.0_f32; total_elems];
        let mut v_htd = vec![0.0_f32; total_elems];
        let mut t_write = 0usize;

        for (page, delta_pos) in &decoded {
            let layer = page
                .layers
                .iter()
                .find(|l| l.layer_id == meta.layer_id)
                .ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!(
                        "composed MKKV page missing expected layer_id {}",
                        meta.layer_id
                    ))
                })?;
            if layer.head_dim != meta.head_dim || layer.is_global != meta.is_global {
                return Err(OxilMongrelKvError::Validation(format!(
                    "composed MKKV layer {} geometry mismatch",
                    meta.layer_id
                )));
            }
            let (mut k_thd, v_thd) =
                dequantize_mkkv_layer_to_f32(layer, page.quant, page.n_tokens, page.n_kv_heads)?;
            if *delta_pos != 0 && layer.is_global && target.global_rope_dim > 0 {
                k_thd = rebase_rope_keys_f32(
                    &k_thd,
                    hd,
                    *delta_pos,
                    target.global_rope_dim,
                    target.global_rope_base,
                    target.rope_style,
                    1.0,
                    None,
                    target.has_k_norm_after_rope,
                    0.0,
                )?;
            }
            transpose_thd_into_htd(
                &k_thd,
                &mut k_htd,
                page.n_tokens as usize,
                total_t,
                t_write,
                n_kv,
                hd,
            );
            transpose_thd_into_htd(
                &v_thd,
                &mut v_htd,
                page.n_tokens as usize,
                total_t,
                t_write,
                n_kv,
                hd,
            );
            t_write += page.n_tokens as usize;
        }
        hydrated_layers.push(SparseMkkvLayerHydration {
            layer_id: meta.layer_id,
            head_dim: meta.head_dim,
            is_global: meta.is_global,
            k_h_t_d: k_htd,
            v_h_t_d: v_htd,
        });
    }

    let first_start = start_pos.unwrap_or(0);
    let page_shas: Vec<&str> = bundles.iter().map(|b| b.blob_sha256.as_str()).collect();
    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundles.iter().find_map(|b| {
                b.manifest
                    .as_ref()
                    .and_then(|m| m.system_prompt_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| specs[0].expected_base_fingerprint())
        .or_else(|| {
            bundles.iter().find_map(|b| {
                b.manifest
                    .as_ref()
                    .and_then(|m| m.base_fingerprint.as_ref())
                    .and_then(|bf| bf.vo_basis_sha256.as_deref())
                    .filter(|s| !s.is_empty())
            })
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        expected_tenant,
        &page_shas,
        effective_sys_sha,
        effective_base_fp,
        first_start,
    )?;

    Ok(HydratedPrefixPlan::SparseMkkv(SparseMkkvHydration {
        scope,
        n_kv_heads,
        start_pos: first_start,
        total_tokens,
        layers: hydrated_layers,
        unpopulated_swa_layers,
        swa_skip_tokens: total_tokens,
        isolation: CacheIsolationToken {
            salt,
            bypass_prefix_cache: true,
            skip_cache_insert: true,
            skip_ssd_hypic: true,
        },
    }))
}
