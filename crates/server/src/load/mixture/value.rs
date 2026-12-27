//! The VRAM of a mixture's devices by value per byte at load (#211, `ares_runtime::worth`):
//! what the expert slots of every layer spare a step, from the usage profile's heat, against
//! what a page of K and V spares in VRAM. With no profile yet every expert of a layer counts as
//! picked as often as any, which is the rule of the near pages before #211.

use ares_core::units::Bytes;
use ares_model::mixture::{Placement, profile_key};
use ares_model::pipeline::Shape;
use ares_runtime::expert_store::ExpertProfile;
use ares_runtime::worth::{self, Ask, ExpertPrices};

use super::super::{LoadError, model_error};
use super::profile_dir;
use crate::plan::LoadOptions;

/// The heat of the experts that the last run of this model left (its usage profile), or `None`
/// where there is none yet or it does not fit the file (the model says why when it reads it).
pub(super) fn usage_heat(
    options: &LoadOptions,
    gguf: &ares_gguf::Gguf,
    config: &Shape,
) -> Option<ExpertProfile> {
    let dir = profile_dir(options)?;
    ExpertProfile::read(&dir, &profile_key(gguf, config)).ok().flatten()
}

/// The bytes of one routed expert of each layer with experts in the mixture of `gguf`. The slots of a layer
/// take its experts' size: the 35B's are of three sizes.
pub(super) fn layer_experts(gguf: &ares_gguf::Gguf) -> Result<Vec<u64>, LoadError> {
    let architecture = ares_model::architectures::of(gguf).ok_or(LoadError::NoArchitecture)?;
    let weights = (architecture.tensors)(gguf).map_err(model_error)?;
    Ok(weights
        .layers
        .iter()
        .filter_map(|layer| layer.ffn.routed())
        .map(|moe| moe.expert_bytes())
        .collect())
}

/// What the expert slots of device `device` spare a step, layer by layer, as one [`Ask`] per
/// layer whose experts it owns (`(layer, ask)`): its `n`th slot of a layer holds the `n`th
/// hottest expert it owns by `heat` (evenly where none is known), whose pick costs `prices`
/// from the tier below for an expert of `expert` bytes, in proportion for the layer's own
/// ([`worth::vram_gains`], `held` the share of what the tier in RAM wants that it holds). A
/// slot of the `l`th layer with experts takes `units[l]` bytes, and a layer keeps a row's picks (the store's
/// floor where the CPU serves what VRAM cannot take, `StoreConfig::vram_floor`).
pub(super) fn slot_asks(
    config: &Shape,
    placement: &Placement,
    device: usize,
    heat: Option<&ExpertProfile>,
    (prices, held): (ExpertPrices, f64),
    (expert, units): (u64, &[u64]),
) -> Vec<(usize, Ask)> {
    let experts = config.experts();
    let flat = vec![0.0f32; experts.count];
    // The profile and the experts' sizes are by the layers' numbers among those with experts.
    (config.moe_layers(0..config.n_layer()).enumerate())
        .filter_map(|(at, layer)| {
            let heat = heat.map_or(flat.as_slice(), |p| p.layer(at));
            let all = worth::picks_of(heat, experts.used as u32);
            let mut owned: Vec<f64> = all
                .iter()
                .enumerate()
                .filter(|(e, _)| placement.owner(layer, *e as u32) == device)
                .map(|(_, p)| *p)
                .collect();
            if owned.is_empty() {
                return None;
            }
            owned.sort_by(|a, b| b.total_cmp(a));
            let unit = units.get(at).copied().unwrap_or(expert);
            let scale = unit as f64 / expert.max(1) as f64;
            let prices = ExpertPrices {
                ram: prices.ram * scale,
                drive: prices.drive.map(|drive| drive * scale),
            };
            let gains = worth::vram_gains(&owned, prices, held);
            let floor = experts.used.min(owned.len());
            Some((layer, Ask { unit, floor, gains }))
        })
        .collect()
}

/// The log's line for the VRAM of one device: the near pages, what the last of them spares a
/// step, and in the plan's model of the slots (`asks` filled into `room` bytes beside the
/// pages) what the last slot of a layer spares. The model is what the pages were weighed
/// against, not the placement: the store plans the slots per layer itself, and the device's
/// line after the load names them (`log_taken`).
pub(super) fn split_line(
    ordinal: u32,
    asks: &[(usize, Ask)],
    room: u64,
    (pages, page_bytes, page_gain): (u32, u64, f64),
) -> String {
    let near = page_bytes * u64::from(pages.saturating_sub(1));
    let for_slots = room.saturating_sub(near);
    let only: Vec<Ask> = asks.iter().map(|(_, a)| a.clone()).collect();
    let Some(split) = worth::fill(for_slots, &only) else {
        return format!("device {ordinal}: no room for slots beside the near pages");
    };
    let last: Vec<f64> =
        split.iter().zip(&only).filter_map(|(n, a)| n.checked_sub(1).map(|i| a.gains[i])).collect();
    let (lo, hi) =
        last.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), g| (lo.min(*g), hi.max(*g)));
    let slots: usize = split.iter().sum();
    let bytes: u64 = split.iter().zip(&only).map(|(n, a)| *n as u64 * a.unit).sum();
    format!(
        "device {ordinal}: K and V of {pages} pages ({}, the last sparing {:.0} ns a step), \
         beside them in the plan's model {slots} expert slots ({}){}",
        Bytes(page_bytes * u64::from(pages)),
        page_gain * 1e9,
        Bytes(bytes),
        if last.is_empty() {
            String::new()
        } else {
            format!(
                ", the last slot of a layer sparing {:.1} to {:.1} ns a step",
                lo * 1e9,
                hi * 1e9
            )
        }
    )
}

#[cfg(test)]
mod tests {
    use ares_model::qwen4exp::synthetic::Synthetic;

    use super::*;

    /// A slot of a layer is priced at the layer's own expert size in the file (review of #211:
    /// one average size for all layers, where the 35B's are of three sizes).
    #[test]
    fn a_layers_slots_take_its_experts_size_in_the_file() {
        let path =
            std::env::temp_dir().join(format!("ares-server-value-{}.gguf", std::process::id()));
        std::fs::write(&path, Synthetic::small(5).bytes()).unwrap();
        let gguf = ares_gguf::Gguf::open(&path).unwrap();
        let (_, config) = ares_model::mixture::describe(&gguf).unwrap();
        let units = layer_experts(&gguf).unwrap();
        let _ = std::fs::remove_file(&path);
        let e = config.experts();
        // Gate, up and down of one expert, all f32.
        let one = (3 * config.n_embd * e.ff * 4) as u64;
        assert_eq!(units, vec![one; config.n_layer()]);
    }
}
