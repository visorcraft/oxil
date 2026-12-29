//! HYPREX SSD-tiered MoE expert planning and lazy safetensors offset extraction for `Qwen4`.

use std::collections::HashMap;
use std::path::PathBuf;

use oxil_backend::oxil_metal::ffi_q4_hyprex::{
    Q4HyprexExpertSpec, Q4HyprexInitDesc, Q4HyprexLayerSpec, Q4HyprexSubTensor, Qwen4HyprexHandle,
    qwen4_hyprex_plan,
};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::weights::WeightStore;
use crate::weights_fuse::{HyprexTieredSwitchDesc, SwitchLinearWeights};

const fn align64(n: u32) -> u32 {
    (n + 63) & !63
}

/// Active HYPREX tiering plan for a `Qwen4MoeModel` load pass.
#[derive(Debug, Clone, Copy)]
pub(super) struct Qwen4HyprexPlan {
    pub pinned_layers: usize,
    pub tiered_layers: usize,
    pub arena_budget_bytes: u64,
    pub max_slab_bytes_override: u64,
    pub experts_per_layer: usize,
    pub est_dense_bytes: u64,
    pub slot_bytes: u64,
}

#[derive(Clone)]
struct TensorLoc {
    path: PathBuf,
    file_start: u64,
    bytes: u64,
    dtype_name: String,
    shape: Vec<usize>,
}

fn loc(store: &mut WeightStore, key: &str) -> Result<TensorLoc, ModelError> {
    let (path, meta) = store.safetensors_tensor_location(key)?;
    let bytes = u64::try_from(meta.file_end.saturating_sub(meta.file_start)).unwrap_or(0);
    let file_start = u64::try_from(meta.file_start).unwrap_or(0);
    Ok(TensorLoc {
        path,
        file_start,
        bytes,
        dtype_name: meta.dtype_name,
        shape: meta.shape,
    })
}

struct ProjRaw {
    bits: u32,
    group_size: u32,
    is_f16: bool,
    out_f: usize,
    in_f: usize,
    w: TensorLoc,
    s: Option<TensorLoc>,
    b: Option<TensorLoc>,
}

fn inspect_proj_raw(
    store: &mut WeightStore,
    prefix: &str,
    ne: usize,
    quant: &QuantizationMap,
) -> Result<Option<ProjRaw>, ModelError> {
    let w_key = format!("{prefix}.weight");
    if !store.contains(&w_key) || store.contains(&format!("{prefix}.tq_words")) {
        return Ok(None);
    }
    let w = loc(store, &w_key)?;
    if w.shape.len() != 3 || w.shape[0] != ne {
        return Ok(None);
    }
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");
    if store.contains(&s_key) {
        if !store.contains(&b_key) {
            return Ok(None);
        }
        let spec = quant.resolve(prefix).or(quant.default.as_ref());
        let Some(spec) = spec else {
            return Ok(None);
        };
        if spec.mode != "affine"
            || !matches!(spec.bits, 2 | 3 | 4 | 5 | 6 | 8)
            || !matches!(spec.group_size, 32 | 64 | 128)
        {
            return Ok(None);
        }
        let s = loc(store, &s_key)?;
        let b = loc(store, &b_key)?;
        if w.dtype_name != "U32"
            || s.dtype_name != b.dtype_name
            || !matches!(s.dtype_name.as_str(), "F16" | "BF16")
            || s.shape != b.shape
            || s.shape.len() != 3
            || s.shape[0] != ne
            || s.shape[1] != w.shape[1]
        {
            return Ok(None);
        }
        let gs = usize::from(spec.group_size);
        let bits = usize::from(spec.bits);
        let out_f = w.shape[1];
        let in_f = s.shape[2].saturating_mul(gs);
        if in_f == 0 || !in_f.is_multiple_of(64) || w.shape[2] != (in_f * bits) / 32 {
            return Ok(None);
        }
        let is_f16 = s.dtype_name == "F16";
        Ok(Some(ProjRaw {
            bits: u32::from(spec.bits),
            group_size: u32::from(spec.group_size),
            is_f16,
            out_f,
            in_f,
            w,
            s: Some(s),
            b: Some(b),
        }))
    } else {
        if !matches!(w.dtype_name.as_str(), "F16" | "BF16") {
            return Ok(None);
        }
        let out_f = w.shape[1];
        let in_f = w.shape[2];
        if in_f == 0 || !in_f.is_multiple_of(64) {
            return Ok(None);
        }
        let is_f16 = w.dtype_name == "F16";
        Ok(Some(ProjRaw {
            bits: 0,
            group_size: 64,
            is_f16,
            out_f,
            in_f,
            w,
            s: None,
            b: None,
        }))
    }
}

enum LayerRaw {
    Separate(Box<(ProjRaw, ProjRaw, ProjRaw)>),
    Fused(Box<(ProjRaw, ProjRaw)>),
}

fn inspect_layer_raw(
    store: &mut WeightStore,
    mlp_prefix: &str,
    config: &Qwen4MoeTextConfig,
    quant: &QuantizationMap,
) -> Result<Option<LayerRaw>, ModelError> {
    let ne = config.num_experts;
    let h = config.hidden_size;
    let prefused_prefix = format!("{mlp_prefix}.switch_mlp.gate_up_proj");
    let down_prefix = format!("{mlp_prefix}.switch_mlp.down_proj");
    if store.contains(&format!("{prefused_prefix}.weight")) {
        let (Some(gu), Some(down)) = (
            inspect_proj_raw(store, &prefused_prefix, ne, quant)?,
            inspect_proj_raw(store, &down_prefix, ne, quant)?,
        ) else {
            return Ok(None);
        };
        if gu.in_f != h
            || down.out_f != h
            || gu.out_f != 2 * down.in_f
            || !down.in_f.is_multiple_of(64)
        {
            return Ok(None);
        }
        return Ok(Some(LayerRaw::Fused(Box::new((gu, down)))));
    }
    let gate_prefix = format!("{mlp_prefix}.switch_mlp.gate_proj");
    let up_prefix = format!("{mlp_prefix}.switch_mlp.up_proj");
    let (Some(gate), Some(up), Some(down)) = (
        inspect_proj_raw(store, &gate_prefix, ne, quant)?,
        inspect_proj_raw(store, &up_prefix, ne, quant)?,
        inspect_proj_raw(store, &down_prefix, ne, quant)?,
    ) else {
        return Ok(None);
    };
    if gate.bits != up.bits
        || gate.group_size != up.group_size
        || gate.is_f16 != up.is_f16
        || gate.in_f != h
        || up.in_f != h
        || gate.out_f != up.out_f
        || gate.out_f != down.in_f
        || down.out_f != h
        || !down.in_f.is_multiple_of(64)
    {
        return Ok(None);
    }
    Ok(Some(LayerRaw::Separate(Box::new((gate, up, down)))))
}

struct SlotLayout {
    o_gu_s: u32,
    o_gu_b: u32,
    o_dn_w: u32,
    o_dn_s: u32,
    o_dn_b: u32,
    slot_bytes: u32,
}

fn compute_slot_layout(raw: &LayerRaw, ne: usize) -> Option<SlotLayout> {
    let ne_u64 = u64::try_from(ne).ok()?;
    let (gu_w_b, gu_sb_b, dn_w_b, dn_sb_b) = match raw {
        LayerRaw::Separate(b) => {
            let (gate, up, down) = b.as_ref();
            let gw = u32::try_from(gate.w.bytes / ne_u64).ok()?;
            let uw = u32::try_from(up.w.bytes / ne_u64).ok()?;
            let gsb = gate
                .s
                .as_ref()
                .map_or(0, |s| u32::try_from(s.bytes / ne_u64).unwrap_or(0));
            let usb =
                up.s.as_ref()
                    .map_or(0, |s| u32::try_from(s.bytes / ne_u64).unwrap_or(0));
            let dw = u32::try_from(down.w.bytes / ne_u64).ok()?;
            let dsb = down
                .s
                .as_ref()
                .map_or(0, |s| u32::try_from(s.bytes / ne_u64).unwrap_or(0));
            (gw.checked_add(uw)?, gsb.checked_add(usb)?, dw, dsb)
        }
        LayerRaw::Fused(b) => {
            let (gu, down) = b.as_ref();
            let guw = u32::try_from(gu.w.bytes / ne_u64).ok()?;
            let gusb =
                gu.s.as_ref()
                    .map_or(0, |s| u32::try_from(s.bytes / ne_u64).unwrap_or(0));
            let dw = u32::try_from(down.w.bytes / ne_u64).ok()?;
            let dsb = down
                .s
                .as_ref()
                .map_or(0, |s| u32::try_from(s.bytes / ne_u64).unwrap_or(0));
            (guw, gusb, dw, dsb)
        }
    };
    let o_gu_s = align64(gu_w_b);
    let o_gu_b = align64(o_gu_s.checked_add(gu_sb_b)?);
    let o_dn_w = align64(o_gu_b.checked_add(gu_sb_b)?);
    let o_dn_s = align64(o_dn_w.checked_add(dn_w_b)?);
    let o_dn_b = align64(o_dn_s.checked_add(dn_sb_b)?);
    let slot_bytes = align64(o_dn_b.checked_add(dn_sb_b)?);
    Some(SlotLayout {
        o_gu_s,
        o_gu_b,
        o_dn_w,
        o_dn_s,
        o_dn_b,
        slot_bytes,
    })
}

fn estimate_dense_trunk_bytes(store: &mut WeightStore) -> u64 {
    let keys: Vec<String> = store
        .safetensors_keys()
        .filter(|k| {
            !k.contains("switch_mlp")
                && !k.contains("ngram_embedding")
                && !k.contains(".ple.")
                && !k.contains("vision")
                && !k.starts_with("mtp.")
                && !k.contains(".mtp.")
        })
        .map(str::to_owned)
        .collect();
    let mut total = 0u64;
    for k in keys {
        if let Ok((_, meta)) = store.safetensors_tensor_location(&k) {
            total = total.saturating_add(
                u64::try_from(meta.file_end.saturating_sub(meta.file_start)).unwrap_or(0),
            );
        }
    }
    total
}

/// Evaluates whether HYPREX tiering should activate for this Qwen4 checkpoint.
///
/// Returns `Ok(None)` cleanly (zero overhead) whenever the checkpoint fits in 92% of Metal's
/// working set, is a `.fitq` / `oQh v2` checkpoint, or `OXIL_NO_HYPREX=1` is set.
pub(super) fn plan_qwen4_hyprex(
    store: &mut WeightStore,
    layers_prefix: &str,
    config: &Qwen4MoeTextConfig,
    quant: &QuantizationMap,
    has_dflash: bool,
) -> Result<Option<Qwen4HyprexPlan>, ModelError> {
    if store.is_fitq()
        || !super::direct_plan::direct_qwen4_enabled()
        || config.num_hidden_layers == 0
        || config.num_experts == 0
        || config.num_experts > 512
    {
        return Ok(None);
    }
    let l0_mlp = format!("{layers_prefix}.0.mlp");
    let Some(raw0) = inspect_layer_raw(store, &l0_mlp, config, quant)? else {
        return Ok(None);
    };
    let Some(sl0) = compute_slot_layout(&raw0, config.num_experts) else {
        return Ok(None);
    };
    let slot_bytes = u64::from(sl0.slot_bytes);
    let est_dense_bytes = estimate_dense_trunk_bytes(store);

    let plan = qwen4_hyprex_plan(
        u32::try_from(config.num_hidden_layers).unwrap_or(0),
        u32::try_from(config.num_experts).unwrap_or(0),
        slot_bytes,
        est_dense_bytes,
        has_dflash,
    );
    if !plan.enabled || plan.tiered_layers == 0 {
        return Ok(None);
    }
    Ok(Some(Qwen4HyprexPlan {
        pinned_layers: usize::try_from(plan.pinned_layers).unwrap_or(0),
        tiered_layers: usize::try_from(plan.tiered_layers).unwrap_or(0),
        arena_budget_bytes: plan.arena_budget_bytes,
        max_slab_bytes_override: plan.max_slab_bytes_override,
        experts_per_layer: config.num_experts,
        est_dense_bytes,
        slot_bytes,
    }))
}

/// Accumulates safetensors shard offsets across all tiered Qwen4 layers and builds the live
/// [`Qwen4HyprexHandle`].
pub(super) struct Qwen4HyprexBuilder {
    plan: Qwen4HyprexPlan,
    shard_map: HashMap<PathBuf, u32>,
    shard_paths: Vec<String>,
    layers: Vec<Q4HyprexLayerSpec>,
}

impl Qwen4HyprexBuilder {
    pub(super) fn new(plan: Qwen4HyprexPlan) -> Self {
        Self {
            plan,
            shard_map: HashMap::new(),
            shard_paths: Vec::new(),
            layers: Vec::with_capacity(plan.tiered_layers),
        }
    }

    fn intern_shard(&mut self, path: &PathBuf) -> Result<u32, ModelError> {
        if let Some(&idx) = self.shard_map.get(path) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.shard_paths.len()).map_err(|_| {
            ModelError::InvalidShape("too many safetensors shards for HYPREX".into())
        })?;
        let s = path
            .to_str()
            .ok_or_else(|| ModelError::InvalidShape("non-UTF8 safetensors shard path".into()))?
            .to_owned();
        self.shard_paths.push(s);
        self.shard_map.insert(path.clone(), idx);
        Ok(idx)
    }

    pub(super) fn add_tiered_layer(
        &mut self,
        store: &mut WeightStore,
        mlp_prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<(SwitchLinearWeights, SwitchLinearWeights), ModelError> {
        let ne = config.num_experts;
        let raw = inspect_layer_raw(store, mlp_prefix, config, quant)?.ok_or_else(|| {
            ModelError::UnsupportedFormat(format!(
                "{mlp_prefix}: incompatible switch_mlp layout for HYPREX tiering"
            ))
        })?;
        let sl = compute_slot_layout(&raw, ne).ok_or_else(|| {
            ModelError::InvalidShape(format!("{mlp_prefix}: HYPREX slot byte overflow"))
        })?;
        let tiered_idx = i32::try_from(self.layers.len())
            .map_err(|_| ModelError::InvalidShape("tiered_layer_idx overflows i32".into()))?;
        let ne_u64 = u64::try_from(ne)
            .map_err(|_| ModelError::InvalidShape("num_experts overflows u64".into()))?;

        let (gu_bits, gu_gs, gu_is_f16, dn_bits, dn_gs, dn_is_f16, ni, h) = match &raw {
            LayerRaw::Separate(b) => {
                let (gate, _, down) = b.as_ref();
                (
                    gate.bits,
                    gate.group_size,
                    gate.is_f16,
                    down.bits,
                    down.group_size,
                    down.is_f16,
                    down.in_f,
                    down.out_f,
                )
            }
            LayerRaw::Fused(b) => {
                let (gu, down) = b.as_ref();
                (
                    gu.bits,
                    gu.group_size,
                    gu.is_f16,
                    down.bits,
                    down.group_size,
                    down.is_f16,
                    down.in_f,
                    down.out_f,
                )
            }
        };

        let mut experts = Vec::with_capacity(ne);
        match &raw {
            LayerRaw::Separate(b) => {
                let (gate, up, down) = b.as_ref();
                let gw_sh = self.intern_shard(&gate.w.path)?;
                let uw_sh = self.intern_shard(&up.w.path)?;
                let dw_sh = self.intern_shard(&down.w.path)?;
                let gw_b = u32::try_from(gate.w.bytes / ne_u64).unwrap_or(0);
                let uw_b = u32::try_from(up.w.bytes / ne_u64).unwrap_or(0);
                let dw_b = u32::try_from(down.w.bytes / ne_u64).unwrap_or(0);
                let gs_info = match (&gate.s, &gate.b, &up.s, &up.b) {
                    (Some(gs), Some(gb), Some(us), Some(ub)) => Some((
                        self.intern_shard(&gs.path)?,
                        gs.file_start,
                        u32::try_from(gs.bytes / ne_u64).unwrap_or(0),
                        self.intern_shard(&gb.path)?,
                        gb.file_start,
                        self.intern_shard(&us.path)?,
                        us.file_start,
                        u32::try_from(us.bytes / ne_u64).unwrap_or(0),
                        self.intern_shard(&ub.path)?,
                        ub.file_start,
                    )),
                    _ => None,
                };
                let ds_info = match (&down.s, &down.b) {
                    (Some(ds), Some(db)) => Some((
                        self.intern_shard(&ds.path)?,
                        ds.file_start,
                        u32::try_from(ds.bytes / ne_u64).unwrap_or(0),
                        self.intern_shard(&db.path)?,
                        db.file_start,
                    )),
                    _ => None,
                };
                for e in 0..ne {
                    let eu = u64::try_from(e).unwrap_or(0);
                    let mut subs = Vec::with_capacity(9);
                    subs.push(Q4HyprexSubTensor {
                        shard_idx: gw_sh,
                        file_off: gate.w.file_start + eu * u64::from(gw_b),
                        bytes: gw_b,
                        dst_off: 0,
                    });
                    subs.push(Q4HyprexSubTensor {
                        shard_idx: uw_sh,
                        file_off: up.w.file_start + eu * u64::from(uw_b),
                        bytes: uw_b,
                        dst_off: gw_b,
                    });
                    if let Some((gsh, gsf, gsb, gbh, gbf, ush, usf, usb, ubh, ubf)) = gs_info {
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: gsh,
                            file_off: gsf + eu * u64::from(gsb),
                            bytes: gsb,
                            dst_off: sl.o_gu_s,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: ush,
                            file_off: usf + eu * u64::from(usb),
                            bytes: usb,
                            dst_off: sl.o_gu_s + gsb,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: gbh,
                            file_off: gbf + eu * u64::from(gsb),
                            bytes: gsb,
                            dst_off: sl.o_gu_b,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: ubh,
                            file_off: ubf + eu * u64::from(usb),
                            bytes: usb,
                            dst_off: sl.o_gu_b + gsb,
                        });
                    }
                    subs.push(Q4HyprexSubTensor {
                        shard_idx: dw_sh,
                        file_off: down.w.file_start + eu * u64::from(dw_b),
                        bytes: dw_b,
                        dst_off: sl.o_dn_w,
                    });
                    if let Some((dsh, dsf, dsb, dbh, dbf)) = ds_info {
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: dsh,
                            file_off: dsf + eu * u64::from(dsb),
                            bytes: dsb,
                            dst_off: sl.o_dn_s,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: dbh,
                            file_off: dbf + eu * u64::from(dsb),
                            bytes: dsb,
                            dst_off: sl.o_dn_b,
                        });
                    }
                    experts.push(Q4HyprexExpertSpec {
                        slot_bytes: sl.slot_bytes,
                        subs,
                    });
                }
            }
            LayerRaw::Fused(b) => {
                let (gu, down) = b.as_ref();
                let guw_sh = self.intern_shard(&gu.w.path)?;
                let dw_sh = self.intern_shard(&down.w.path)?;
                let guw_b = u32::try_from(gu.w.bytes / ne_u64).unwrap_or(0);
                let dw_b = u32::try_from(down.w.bytes / ne_u64).unwrap_or(0);
                let gus_info = match (&gu.s, &gu.b) {
                    (Some(s), Some(b)) => Some((
                        self.intern_shard(&s.path)?,
                        s.file_start,
                        u32::try_from(s.bytes / ne_u64).unwrap_or(0),
                        self.intern_shard(&b.path)?,
                        b.file_start,
                    )),
                    _ => None,
                };
                let ds_info = match (&down.s, &down.b) {
                    (Some(s), Some(b)) => Some((
                        self.intern_shard(&s.path)?,
                        s.file_start,
                        u32::try_from(s.bytes / ne_u64).unwrap_or(0),
                        self.intern_shard(&b.path)?,
                        b.file_start,
                    )),
                    _ => None,
                };
                for e in 0..ne {
                    let eu = u64::try_from(e).unwrap_or(0);
                    let mut subs = Vec::with_capacity(6);
                    subs.push(Q4HyprexSubTensor {
                        shard_idx: guw_sh,
                        file_off: gu.w.file_start + eu * u64::from(guw_b),
                        bytes: guw_b,
                        dst_off: 0,
                    });
                    if let Some((sh, sf, sb, bh, bf)) = gus_info {
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: sh,
                            file_off: sf + eu * u64::from(sb),
                            bytes: sb,
                            dst_off: sl.o_gu_s,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: bh,
                            file_off: bf + eu * u64::from(sb),
                            bytes: sb,
                            dst_off: sl.o_gu_b,
                        });
                    }
                    subs.push(Q4HyprexSubTensor {
                        shard_idx: dw_sh,
                        file_off: down.w.file_start + eu * u64::from(dw_b),
                        bytes: dw_b,
                        dst_off: sl.o_dn_w,
                    });
                    if let Some((sh, sf, sb, bh, bf)) = ds_info {
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: sh,
                            file_off: sf + eu * u64::from(sb),
                            bytes: sb,
                            dst_off: sl.o_dn_s,
                        });
                        subs.push(Q4HyprexSubTensor {
                            shard_idx: bh,
                            file_off: bf + eu * u64::from(sb),
                            bytes: sb,
                            dst_off: sl.o_dn_b,
                        });
                    }
                    experts.push(Q4HyprexExpertSpec {
                        slot_bytes: sl.slot_bytes,
                        subs,
                    });
                }
            }
        }

        self.layers.push(Q4HyprexLayerSpec {
            gu_bits,
            gu_group_size: gu_gs,
            gu_is_f16,
            dn_bits,
            dn_group_size: dn_gs,
            dn_is_f16,
            o_gu_s: sl.o_gu_s,
            o_gu_b: sl.o_gu_b,
            o_dn_w: sl.o_dn_w,
            o_dn_s: sl.o_dn_s,
            o_dn_b: sl.o_dn_b,
            experts,
        });

        let gu_sw = SwitchLinearWeights::HyprexTiered(Box::new(HyprexTieredSwitchDesc {
            num_experts: ne,
            out_features: 2 * ni,
            in_features: h,
            bits: gu_bits,
            group_size: gu_gs,
            is_f16: gu_is_f16,
            tiered_layer_idx: tiered_idx,
        }));
        let dn_sw = SwitchLinearWeights::HyprexTiered(Box::new(HyprexTieredSwitchDesc {
            num_experts: ne,
            out_features: h,
            in_features: ni,
            bits: dn_bits,
            group_size: dn_gs,
            is_f16: dn_is_f16,
            tiered_layer_idx: tiered_idx,
        }));
        Ok((gu_sw, dn_sw))
    }

    pub(super) fn finish(self) -> Result<Qwen4HyprexHandle, ModelError> {
        let pinned_exp_bytes = u64::try_from(self.plan.pinned_layers)
            .unwrap_or(0)
            .saturating_mul(u64::try_from(self.plan.experts_per_layer).unwrap_or(0))
            .saturating_mul(self.plan.slot_bytes);
        let desc = Q4HyprexInitDesc {
            shard_paths: self.shard_paths,
            pinned_layers: u32::try_from(self.plan.pinned_layers).unwrap_or(0),
            experts_per_layer: u32::try_from(self.plan.experts_per_layer).unwrap_or(0),
            arena_budget_bytes: self.plan.arena_budget_bytes,
            max_slab_bytes_override: self.plan.max_slab_bytes_override,
            dense_resident_bytes: self.plan.est_dense_bytes.saturating_add(pinned_exp_bytes),
            layers: self.layers,
        };
        Qwen4HyprexHandle::create(&desc)
            .map_err(|e| ModelError::UnsupportedFormat(format!("oxil-q4-hyprex init failed: {e}")))
    }
}
