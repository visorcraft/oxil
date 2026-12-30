//! Hybrid recurrent-state hydration for Qwen4 (`MHSP` v1/v2) and Cascade 3 (`CHSP` v1/v2).

use mongrelkv::{
    CascadeStatePage, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_MTP, MHSP_LAYER_TYPE_QSA,
    Qwen4StatePage, dequantize_hybrid_kv_to_f32, try_compute_prefix_cache_isolation_salt,
    verify_page_security,
};

use crate::OxilMongrelKvError;
use crate::arch::{CascadeTargetGeometry, Qwen4TargetGeometry};
use crate::hydrate::{
    CacheIsolationToken, CascadeAttnHydration, CascadeChspHydration, CascadeMambaHydration,
    HydratedPrefixPlan, Qwen4GdnHydration, Qwen4MhspHydration, Qwen4QsaHydration,
};
use crate::hydrate_io::{LoadedFileBundle, check_request_sys_expectation, transpose_thd_into_htd};
use crate::policy::MongrelKvServerConfig;
use crate::request::MongrelKvPageSpec;

pub(crate) fn hydrate_mhsp_page(
    config: &MongrelKvServerConfig,
    target: &Qwen4TargetGeometry,
    spec: &MongrelKvPageSpec,
    bundle: &LoadedFileBundle,
    request_system_prompt_sha256: Option<&str>,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    check_request_sys_expectation(spec, request_system_prompt_sha256)?;
    let p_orig = bundle
        .manifest
        .as_ref()
        .and_then(|m| m.captured_token_origin)
        .unwrap_or(0);
    if p_orig != 0 {
        return Err(OxilMongrelKvError::Validation(format!(
            "MHSP hybrid recurrent-state pages require captured_token_origin == 0 (got {p_orig})"
        )));
    }
    let page = Qwen4StatePage::decode(&bundle.blob)?;
    let mut policy = config.build_page_policy(spec)?;
    if bundle.manifest.is_none() {
        policy.current_unix_ts = None;
    }
    verify_page_security(
        &bundle.blob,
        &policy,
        bundle.manifest.as_ref(),
        bundle.raw_sidecar.as_deref(),
        None,
        Some(&page.envelope),
        request_system_prompt_sha256,
        spec.expected_base_fingerprint(),
    )?;
    target.validate_mhsp_page(&page)?;

    let recurrent_quant = page.recurrent_quant()?;
    let n_pos = page.envelope.n_pos;
    let is_q8 = page.header.kv_type.is_q8_0();
    let n_kv = page.header.n_kv_heads;
    let hd = page.header.head_dim;
    let gdn_c = u32::try_from(page.header.gdn_c()?)
        .map_err(|_| OxilMongrelKvError::Validation("MHSP gdn_c overflows u32".into()))?;

    let mut qsa_layers =
        Vec::with_capacity(page.header.n_qsa as usize + usize::from(page.header.has_mtp));
    let mut gdn_layers = Vec::with_capacity(page.header.n_gdn as usize);

    for layer in &page.layers {
        match layer.row.layer_type {
            MHSP_LAYER_TYPE_QSA | MHSP_LAYER_TYPE_MTP => {
                let k_bytes = layer.k_bytes.as_deref().ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!(
                        "MHSP attention layer {} missing K tensor",
                        layer.row.layer_id
                    ))
                })?;
                let v_bytes = layer.v_bytes.as_deref().ok_or_else(|| {
                    OxilMongrelKvError::Validation(format!(
                        "MHSP attention layer {} missing V tensor",
                        layer.row.layer_id
                    ))
                })?;
                let k_thd = dequantize_hybrid_kv_to_f32(k_bytes, is_q8, n_pos, n_kv, hd, "MHSP K")?;
                let v_thd = dequantize_hybrid_kv_to_f32(v_bytes, is_q8, n_pos, n_kv, hd, "MHSP V")?;
                let mut k_htd = vec![0.0_f32; k_thd.len()];
                let mut v_htd = vec![0.0_f32; v_thd.len()];
                transpose_thd_into_htd(
                    &k_thd,
                    &mut k_htd,
                    n_pos as usize,
                    n_pos as usize,
                    0,
                    n_kv as usize,
                    hd as usize,
                );
                transpose_thd_into_htd(
                    &v_thd,
                    &mut v_htd,
                    n_pos as usize,
                    n_pos as usize,
                    0,
                    n_kv as usize,
                    hd as usize,
                );
                let is_mtp = layer.row.layer_type == MHSP_LAYER_TYPE_MTP;
                let (indexer_ring, pooled_index_keys) = if let Some(idx) = layer.indexer.as_ref() {
                    (Some(idx.ring.clone()), Some(idx.pooled_keys.clone()))
                } else {
                    let stride = (layer.row.pool_stride as usize).max(1);
                    let needs_indexer = !is_mtp
                        && (n_pos > 0
                            || layer.row.n_pool > 0
                            || !(n_pos as usize).is_multiple_of(stride));
                    if needs_indexer {
                        return Err(OxilMongrelKvError::Validation(format!(
                            "MHSP QSA layer {} missing required indexer state for n_pos={n_pos}",
                            layer.row.layer_id
                        )));
                    }
                    (None, None)
                };
                qsa_layers.push(Qwen4QsaHydration {
                    layer_id: layer.row.layer_id,
                    is_mtp,
                    k_h_t_d: k_htd,
                    v_h_t_d: v_htd,
                    indexer_ring,
                    pooled_index_keys,
                    pool_stride: layer.row.pool_stride,
                    n_pool: layer.row.n_pool,
                });
            }
            MHSP_LAYER_TYPE_GDN => {
                let (conv_state, recurrent_state) = match layer.gdn.as_ref() {
                    Some(g) => (g.conv_state.clone(), g.state.clone()),
                    None => (None, None),
                };
                if n_pos > 0 && (conv_state.is_none() || recurrent_state.is_none()) {
                    return Err(OxilMongrelKvError::Validation(format!(
                        "MHSP GDN layer {} missing required conv_state/recurrent_state for n_pos={n_pos}",
                        layer.row.layer_id
                    )));
                }
                gdn_layers.push(Qwen4GdnHydration {
                    layer_id: layer.row.layer_id,
                    conv_state,
                    recurrent_state,
                });
            }
            other => {
                return Err(OxilMongrelKvError::Validation(format!(
                    "unexpected MHSP layer_type {other}"
                )));
            }
        }
    }

    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| spec.expected_base_fingerprint())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref())
                .and_then(|bf| bf.vo_basis_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        spec.tenant_id(),
        &[bundle.blob_sha256.as_str()],
        effective_sys_sha,
        effective_base_fp,
        0,
    )?;
    Ok(HydratedPrefixPlan::Qwen4Mhsp(Box::new(
        Qwen4MhspHydration {
            version: page.envelope.version,
            recurrent_quant,
            n_pos,
            tmax: page.envelope.tmax,
            n_kv_heads: n_kv,
            head_dim: hd,
            idx_hd: page.header.idx_hd,
            ple_index: page.header.ple_index,
            hc: page.header.hc,
            hidden: page.header.hidden,
            gdn_c,
            gdn_dconv: page.header.gdn_dconv,
            gdn_nv: page.header.gdn_nv,
            gdn_dv: page.header.gdn_dv,
            gdn_dk: page.header.gdn_dk,
            ple_conv_k: page.header.ple_conv_k,
            ple_ngram: page.header.ple_ngram,
            qsa_layers,
            gdn_layers,
            ple_conv: page.ple_conv,
            ple_token_history: page.tok_hist.into_iter().map(i64::from).collect(),
            last_h_nextn: page.last_h_nextn,
            isolation: CacheIsolationToken {
                salt,
                bypass_prefix_cache: true,
                skip_cache_insert: true,
                skip_ssd_hypic: true,
            },
        },
    )))
}

pub(crate) fn hydrate_chsp_page(
    config: &MongrelKvServerConfig,
    target: &CascadeTargetGeometry,
    spec: &MongrelKvPageSpec,
    bundle: &LoadedFileBundle,
    request_system_prompt_sha256: Option<&str>,
) -> Result<HydratedPrefixPlan, OxilMongrelKvError> {
    check_request_sys_expectation(spec, request_system_prompt_sha256)?;
    let p_orig = bundle
        .manifest
        .as_ref()
        .and_then(|m| m.captured_token_origin)
        .unwrap_or(0);
    if p_orig != 0 {
        return Err(OxilMongrelKvError::Validation(format!(
            "CHSP hybrid recurrent-state pages require captured_token_origin == 0 (got {p_orig})"
        )));
    }
    let page = CascadeStatePage::decode(&bundle.blob)?;
    let mut policy = config.build_page_policy(spec)?;
    if bundle.manifest.is_none() {
        policy.current_unix_ts = None;
    }
    verify_page_security(
        &bundle.blob,
        &policy,
        bundle.manifest.as_ref(),
        bundle.raw_sidecar.as_deref(),
        None,
        Some(&page.envelope),
        request_system_prompt_sha256,
        spec.expected_base_fingerprint(),
    )?;
    target.validate_chsp_page(&page)?;

    let recurrent_quant = page.recurrent_quant()?;
    let n_pos = page.envelope.n_pos;
    let is_q8 = page.header.kv_type.is_q8_0();
    let n_kv = page.header.n_kv_heads;
    let hd = page.header.head_dim;

    let mamba_layers = page
        .mamba_layers
        .into_iter()
        .enumerate()
        .map(|(mamba_idx, m)| CascadeMambaHydration {
            mamba_idx,
            conv_state: m.conv_state,
            ssm_state: m.ssm_state,
        })
        .collect();

    let mut attn_layers = Vec::with_capacity(page.attn_layers.len());
    for (attn_idx, a) in page.attn_layers.iter().enumerate() {
        let k_thd = dequantize_hybrid_kv_to_f32(&a.k_bytes, is_q8, n_pos, n_kv, hd, "CHSP K")?;
        let v_thd = dequantize_hybrid_kv_to_f32(&a.v_bytes, is_q8, n_pos, n_kv, hd, "CHSP V")?;
        let mut k_htd = vec![0.0_f32; k_thd.len()];
        let mut v_htd = vec![0.0_f32; v_thd.len()];
        transpose_thd_into_htd(
            &k_thd,
            &mut k_htd,
            n_pos as usize,
            n_pos as usize,
            0,
            n_kv as usize,
            hd as usize,
        );
        transpose_thd_into_htd(
            &v_thd,
            &mut v_htd,
            n_pos as usize,
            n_pos as usize,
            0,
            n_kv as usize,
            hd as usize,
        );
        attn_layers.push(CascadeAttnHydration {
            attn_idx,
            k_h_t_d: k_htd,
            v_h_t_d: v_htd,
        });
    }

    let effective_sys_sha = request_system_prompt_sha256
        .or(config.expected_system_prompt_sha256.as_deref())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.system_prompt_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let effective_base_fp = config
        .expected_base_fingerprint
        .as_deref()
        .or_else(|| spec.expected_base_fingerprint())
        .or_else(|| {
            bundle
                .manifest
                .as_ref()
                .and_then(|m| m.base_fingerprint.as_ref())
                .and_then(|bf| bf.vo_basis_sha256.as_deref())
                .filter(|s| !s.is_empty())
        });
    let salt = try_compute_prefix_cache_isolation_salt(
        spec.tenant_id(),
        &[bundle.blob_sha256.as_str()],
        effective_sys_sha,
        effective_base_fp,
        0,
    )?;
    Ok(HydratedPrefixPlan::CascadeChsp(Box::new(
        CascadeChspHydration {
            version: page.envelope.version,
            recurrent_quant,
            n_pos,
            tmax: page.envelope.tmax,
            n_kv_heads: n_kv,
            head_dim: hd,
            rope_dim: page.header.rope_dim,
            mamba_layers,
            attn_layers,
            last_hidden: page.last_hidden,
            isolation: CacheIsolationToken {
                salt,
                bypass_prefix_cache: true,
                skip_cache_insert: true,
                skip_ssd_hypic: true,
            },
        },
    )))
}
