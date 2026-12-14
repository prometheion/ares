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
use crate::load::join;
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

/// What the expert slots of device `device` spare a step, layer by layer, as one [`Ask`] per
/// layer whose experts it owns (`(layer, ask)`): its `n`th slot of a layer holds the `n`th
/// hottest expert it owns by `heat` (evenly where none is known), whose pick costs `prices`
/// from the tier below ([`worth::vram_gains`], `held` the share of what the tier in RAM wants
/// that it holds). A slot takes `expert` bytes.
pub(super) fn slot_asks(
    config: &Config,
    placement: &Placement,
    device: usize,
    heat: Option<&ExpertProfile>,
    (prices, held): (ExpertPrices, f64),
    expert: u64,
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
            let gains = worth::vram_gains(&owned, prices, held);
            Some((layer, Ask { unit: expert, floor: 0, gains }))
        })
        .collect()
}

/// The log's line for the VRAM of one device: the slots each layer gets of `room` bytes by
/// value per byte beside `pages` near pages of `page_bytes`, and what the last slot of a layer
/// and the last near page spare a step.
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
    let first = asks.first().map_or(0, |(l, _)| *l);
    format!(
        "device {ordinal}: K and V of {pages} pages ({}, the last sparing {:.0} ns a step), {slots} \
         expert slots ({}) as layers {first} on take them [{}]{}",
        Bytes(page_bytes * u64::from(pages)),
        page_gain * 1e9,
        Bytes(only.first().map_or(0, |a| a.unit) * slots as u64),
        join(split.iter().map(|n| n.to_string()), " "),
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
