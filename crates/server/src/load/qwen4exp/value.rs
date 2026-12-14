//! The VRAM of a mixture's devices by value per byte at load (#211, `ares_runtime::worth`):
//! what the expert slots of every layer spare a step, from the usage profile's heat, against
//! what a page of K and V spares in VRAM. With no profile yet every expert of a layer counts as
//! picked as often as any, which is the rule of the near pages before #211.

use ares_core::units::Bytes;
use ares_model::qwen4exp::Config;
use ares_model::qwen4exp::device::{Placement, profile_key};
use ares_runtime::expert_store::ExpertProfile;
use ares_runtime::worth::{self, Ask, ExpertPrices};

use super::profile_dir;
use crate::plan::LoadOptions;

/// The heat of the experts that the last run of this model left (its usage profile), or `None`
/// where there is none yet or it does not fit the file (the model says why when it reads it).
pub(super) fn usage_heat(
    options: &LoadOptions,
    gguf: &ares_gguf::Gguf,
    config: &Config,
) -> Option<ExpertProfile> {
    let dir = profile_dir(options)?;
    ExpertProfile::read(&dir, &profile_key(gguf, config)).ok().flatten()
}

/// The bytes of one routed expert of each layer in `gguf` (its tensors named `blk.N.*_exps*`
/// over the experts), `average` for a layer whose tensors the file does not name so. The slots
/// of a layer take its experts' size: the 35B's are of three sizes.
pub(super) fn layer_experts(gguf: &ares_gguf::Gguf, config: &Config, average: u64) -> Vec<u64> {
    let count = config.experts().count.max(1) as u64;
    let mut bytes = vec![0u64; config.n_layer];
    for tensor in gguf.tensors() {
        let Some(rest) = tensor.name.strip_prefix("blk.") else { continue };
        let Some((layer, name)) = rest.split_once('.') else { continue };
        if let (Ok(layer), true) = (layer.parse::<usize>(), name.contains("_exps"))
            && let Some(b) = bytes.get_mut(layer)
        {
            *b += tensor.size;
        }
    }
    bytes.into_iter().map(|b| if b > 0 { b / count } else { average }).collect()
}

/// What the expert slots of device `device` spare a step, layer by layer, as one [`Ask`] per
/// layer whose experts it owns (`(layer, ask)`): its `n`th slot of a layer holds the `n`th
/// hottest expert it owns by `heat` (evenly where none is known), whose pick costs `prices`
/// from the tier below for an expert of `expert` bytes, in proportion for the layer's own
/// ([`worth::vram_gains`], `held` the share of what the tier in RAM wants that it holds). A
/// slot of layer `l` takes `units[l]` bytes, and a layer keeps a row's picks (the store's
/// floor where the CPU serves what VRAM cannot take, `StoreConfig::vram_floor`).
pub(super) fn slot_asks(
    config: &Config,
    placement: &Placement,
    device: usize,
    heat: Option<&ExpertProfile>,
    (prices, held): (ExpertPrices, f64),
    (expert, units): (u64, &[u64]),
) -> Vec<(usize, Ask)> {
    let experts = config.experts();
    let flat = vec![0.0f32; experts.count];
    (0..config.n_layer)
        .filter_map(|layer| {
            let heat = heat.map_or(flat.as_slice(), |p| p.layer(layer));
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
            let unit = units.get(layer).copied().unwrap_or(expert);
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
        let config = Config::from_gguf(&gguf).unwrap();
        let units = layer_experts(&gguf, &config, 7);
        let _ = std::fs::remove_file(&path);
        let e = config.experts();
        // Gate, up and down of one expert, all f32.
        let one = (3 * config.n_embd * e.ff * 4) as u64;
        assert_eq!(units, vec![one; config.n_layer]);
    }
}
