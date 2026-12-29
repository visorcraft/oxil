//! Universal Direct Metal 4 Transformer target-geometry bridge for sparse `MKKV` v1/v2 pages.

use oxil_mongrelkv::{LayerAttentionKind, RopeStyle, UniversalTargetGeometry};

use crate::univ::{UnivFamily, UniversalConfig};

/// Builds a canonical [`UniversalTargetGeometry`] from an OXIL [`UniversalConfig`].
#[must_use]
pub fn universal_target_geometry(cfg: &UniversalConfig) -> UniversalTargetGeometry {
    let layer_kinds: Vec<LayerAttentionKind> = cfg
        .layer_schedule
        .iter()
        .map(|sched| {
            if sched.is_sliding {
                LayerAttentionKind::SlidingWindow {
                    window: sched.sliding_window,
                }
            } else {
                LayerAttentionKind::Global
            }
        })
        .collect();
    let global_sched = cfg.layer_schedule.iter().find(|s| !s.is_sliding);
    let global_rope_base = global_sched
        .filter(|s| s.has_rope && s.rope_theta > 1.0)
        .map_or(1_000_000.0, |s| f64::from(s.rope_theta));
    let global_rope_dim = match global_sched {
        Some(s) if !s.has_rope => 0,
        _ => cfg.head_dim,
    };
    let rope_style = match cfg.family {
        UnivFamily::Gemma2 | UnivFamily::Gemma3 => RopeStyle::Gemma4Proportional,
        _ => RopeStyle::NeoX,
    };
    UniversalTargetGeometry {
        family: cfg.family.as_str().to_owned(),
        num_layers: u16::try_from(cfg.num_layers).unwrap_or(0),
        num_kv_heads: u16::try_from(cfg.num_kv_heads).unwrap_or(0),
        global_head_dim: u16::try_from(cfg.head_dim).unwrap_or(0),
        local_head_dim: u16::try_from(cfg.head_dim).unwrap_or(0),
        global_rope_dim,
        global_rope_base,
        rope_style,
        layer_kinds,
        has_k_norm_after_rope: false,
        max_context_tokens: cfg.max_position_embeddings,
    }
}
