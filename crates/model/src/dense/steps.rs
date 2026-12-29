//! How wide the steps are that prompts are read in, and the groups a split cuts them into.
//!
//! **One device.** The tile kernels are as fast a row at 512 rows as at any more, so for them a
//! wider step only takes memory ([`super::Options::max_rows`]). The kernels that decode every
//! weight once a launch (`ares_cuda::Kernels::measure_gangs`) are faster the wider the step is.
//! They exist for the weight types without a device layout, so what a step of [`WIDE_ROWS`] rows
//! gains is a matter of the file and the card: 17 % of the products of Muse Glimmer in `IQ2_XXS`
//! on an RTX 4070, nothing for a file of `Q4_K`. [`wide_steps`] measures it before the model is
//! planned, and the plan takes the memory where it pays and is there.
//!
//! **Several devices** work on different groups of a step's rows at once ([`group_rows`]), and
//! there a wide step pays for every file on CUDA (on Vulkan not at every depth: the server takes
//! none there). Under a layer split a device waits for the first group of a step and is idle
//! after its last, so four groups of 256 rows keep two devices busier than two do. Under a tensor
//! split one group's partial results travel while the next one computes, which takes two groups;
//! two of 512 rows cost less a row than two of 256, because small matrices take the time of a
//! launch whatever the rows.

use ares_gpu::{GangAsk, Gangs, Gpu, Kernels as _};
use ares_runtime::{ModelError, Split};

use super::choose::{MatrixShape, gang_buffer};
use super::plan::Estimate;
use crate::pipeline::tensors::MixerTensors;

/// The rows of a wide step. Twice as many again read Muse Glimmer 2 % faster on an RTX 4070 and
/// take three times the memory.
pub const WIDE_ROWS: u32 = 1024;
/// The rows prompt kernels take in one block, and the cells of a tile of K and V: from 256 rows on
/// a step of any whole number of them costs about the same a row.
pub(super) const TILE_ROWS: u32 = 128;
/// The least part of the weights that types with such kernels must have for the measurement to be
/// made: with less, a product a third faster would not make [`WORTH`].
const LEAST_PART: f64 = 0.125;
/// The least gain in the time of the products a row that is worth the memory of a wide step.
const WORTH: f64 = 0.05;
/// The part of a wide step that has to fit the time a step may take: 768 rows, where the kernels
/// still give most of what they give at 1024.
const LEAST_FIT: f64 = 0.75;

/// The rows of the groups that a step of `rows` certain rows is cut into under `split`, with
/// [`super::Options::pipeline_rows`] as `per`; `None`: the step goes whole.
///
/// The groups are full ones and a rest, not equal parts, so that all rows but the rest run at a
/// size the tensor-core kernels like (Qwen3.8-27B on an RTX 4070 with an RTX 3060: a prompt in
/// groups of 171 rows is read at 1007 tokens per second and in groups of 256 at 1464).
///
/// - A layer split hands over groups of `per` rows once there are two full ones.
/// - A tensor split cuts a step of more rows than that into two groups, of whole tiles and of up
///   to twice `per` rows; more groups only where two of that size do not hold the step.
pub(super) fn group_rows(split: Split, per: u32, rows: u32) -> Option<u32> {
    match split {
        _ if per == 0 => None,
        Split::Layer if rows >= 2 * per => Some(per),
        Split::Tensor if rows > per => {
            Some(rows.div_ceil(2).next_multiple_of(TILE_ROWS).clamp(per, 2 * per))
        }
        _ => None,
    }
}

/// The most groups a step of up to `max_rows` rows is cut into, and the most rows of a group (of
/// a whole step where none is cut).
pub(super) fn most_groups(split: Split, per: u32, max_rows: u32) -> (u32, u32) {
    (1..=max_rows).fold((1, 1), |(groups, most), rows| {
        let group = group_rows(split, per, rows).unwrap_or(rows).min(rows);
        (groups.max(rows.div_ceil(group)), most.max(group))
    })
}

/// What steps of [`WIDE_ROWS`] rows were measured to give over steps of `rows`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideSteps {
    pub rows: u32,
    /// The milliseconds of all weight products of a step of `rows` rows, and those of half a
    /// wide one if it is twice as wide: the times of as many rows.
    pub products_ms: [f64; 2],
}

impl WideSteps {
    /// The gain in speed of the products: 0.13 for 13 % more rows a second.
    pub fn gain(&self) -> f64 {
        self.products_ms[0] / self.products_ms[1].max(1e-9) - 1.0
    }

    /// The milliseconds of the products of a whole wide step.
    pub fn wide_ms(&self) -> f64 {
        self.products_ms[1] * f64::from(WIDE_ROWS) / f64::from(self.rows)
    }

    /// Whether that is worth a wide step's memory where there is room for it: a prompt read alone
    /// takes no more rows than fit `bound_ms`, so on a card where three quarters of a wide step do
    /// not, the memory would lie idle.
    pub fn pay(&self, bound_ms: f64) -> bool {
        self.gain() >= WORTH && self.wide_ms() * LEAST_FIT <= bound_ms
    }
}

/// The matrices that multiply every row of a prompt, on a device that holds the whole model.
fn matrices(estimate: &Estimate<'_>) -> Vec<MatrixShape> {
    let mut all = Vec::new();
    for layer in &estimate.tensors().layers {
        let ffn = layer.ffn.dense();
        let mut of: Vec<_> = ffn.gate.iter().chain([&ffn.up, &ffn.down]).collect();
        match &layer.mixer {
            MixerTensors::Recurrent(r) => {
                of.extend(r.qkv.matrices().chain([&r.gate, &r.beta, &r.alpha, &r.out]));
            }
            MixerTensors::Attention(a) => {
                of.extend([&a.q, &a.k, &a.v, &a.out]);
                of.extend(a.gate.own());
            }
        }
        all.extend(of.into_iter().map(|m| (m.ty(), m.rows() as u32, m.cols() as u32)));
    }
    all
}

/// The matrices of `all` whose weight types have kernels on `device` that gain by a wide step,
/// where they are enough of the weights to be worth a measurement; else `None`.
fn served<'m, B: Gpu>(all: &'m [MatrixShape], device: &B::Device) -> Option<Vec<&'m MatrixShape>> {
    let of = |shapes: &mut dyn Iterator<Item = &MatrixShape>| shapes.map(weights).sum::<f64>();
    let served: Vec<_> = all.iter().filter(|s| B::Kernels::has_gang(device, s.0)).collect();
    let (part, total) = (of(&mut served.iter().copied()), of(&mut all.iter()));
    (total > 0.0 && part >= LEAST_PART * total).then_some(served)
}

fn weights(shape: &MatrixShape) -> f64 {
    f64::from(shape.1) * f64::from(shape.2)
}

/// The kernels that measured them, and the matrices that [`gaining`] finds.
type Gaining<B> = (<B as Gpu>::Kernels, Vec<MatrixShape>);

/// The matrices of `all` whose products a wide step makes faster on `device`, where they are
/// enough of the weights: those that [`served`] finds, without the ones that take the FP4 products
/// in a step of `rows` rows (measured here, once a process). FP4 decodes nothing, so it is as fast
/// a row in either step.
fn gaining<B: Gpu>(
    all: &[MatrixShape],
    device: &B::Device,
    rows: u32,
) -> Result<Option<Gaining<B>>, ModelError> {
    let Some(served) = served::<B>(all, device).filter(|_| rows < WIDE_ROWS) else {
        return Ok(None);
    };
    let kernels = B::Kernels::load(device)?;
    let mut types: Vec<_> = served.iter().map(|shape| shape.0).collect();
    types.sort_by_key(|ty| ty.name());
    types.dedup();
    for ty in types {
        kernels.measure_fp4(ty)?;
    }
    let decoded: Vec<MatrixShape> =
        served.into_iter().filter(|s| !kernels.takes_fp4(s.0, s.2, rows)).copied().collect();
    let of = |shapes: &[MatrixShape]| shapes.iter().map(weights).sum::<f64>();
    let enough = of(&decoded) >= LEAST_PART * of(all);
    Ok(enough.then_some((kernels, decoded)))
}

/// Whether steps of [`WIDE_ROWS`] rows may give the products of the model of `estimate` anything
/// on `device` over steps of `rows` rows: whether [`wide_steps`] would measure it.
pub fn may_gain<B: Gpu>(
    estimate: &Estimate<'_>,
    device: &B::Device,
    rows: u32,
) -> Result<bool, ModelError> {
    Ok(gaining::<B>(&matrices(estimate), device, rows)?.is_some())
}

/// Measures on `device`, which holds nothing of the model yet, what steps of [`WIDE_ROWS`] rows
/// give the products of the model of `estimate` over steps of `rows` rows; `None` where too few
/// of its weights have kernels that gain by it, which costs nothing.
///
/// The weights without such kernels count with the rate the tile kernels of the others were
/// measured at: they take as long a row in either step. What else a step computes (attention,
/// norms) does too, and is left out.
pub fn wide_steps<B: Gpu>(
    estimate: &Estimate<'_>,
    device: &B::Device,
    rows: u32,
) -> Result<Option<WideSteps>, ModelError> {
    let all = matrices(estimate);
    let total: f64 = all.iter().map(weights).sum();
    let Some((kernels, shapes)) = gaining::<B>(&all, device, rows)? else { return Ok(None) };
    let buffer = gang_buffer::<B>(&all, WIDE_ROWS);
    let found = kernels.measure_gangs(GangAsk {
        shapes: &shapes,
        max_rows: WIDE_ROWS,
        buffer,
        take: Gangs::Measured,
    })?;
    let measured = all.iter().filter_map(|shape| {
        let choice = found.iter().find(|c| (c.ty, c.n_out, c.n_in) == *shape)?;
        Some((weights(shape), f64::from(choice.ms(rows)?), f64::from(choice.ms(WIDE_ROWS)?)))
    });
    let (known, narrow, wide) =
        measured.fold((0.0, 0.0, 0.0), |sum, m| (sum.0 + m.0, sum.1 + m.1, sum.2 + m.2));
    if known == 0.0 {
        return Ok(None);
    }
    let rest = narrow / known * (total - known);
    let same_rows = f64::from(rows) / f64::from(WIDE_ROWS);
    Ok(Some(WideSteps { rows, products_ms: [narrow + rest, wide * same_rows + rest] }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_cuts_a_step_into_groups_that_overlap() {
        let tensor = |rows| group_rows(Split::Tensor, 256, rows);
        assert_eq!([256, 257, 512].map(tensor), [None, Some(256), Some(256)]);
        assert_eq!([600, 768, 1000, 1024].map(tensor), [384, 384, 512, 512].map(Some));
        assert_eq!(tensor(2048), Some(512), "no group is wider");
        let layer = |rows| group_rows(Split::Layer, 256, rows);
        assert_eq!([511, 512, 1024].map(layer), [None, Some(256), Some(256)]);
        assert_eq!(group_rows(Split::Single, 256, 1024), None);
        assert_eq!(group_rows(Split::Tensor, 0, 1024), None);
        assert_eq!(group_rows(Split::Tensor, 16, 64), Some(32), "a test's small groups");

        assert_eq!(most_groups(Split::Tensor, 256, 512), (2, 256));
        assert_eq!(most_groups(Split::Tensor, 256, 1024), (2, 512));
        assert_eq!(most_groups(Split::Tensor, 256, 2048), (4, 512));
        assert_eq!(most_groups(Split::Layer, 256, 1024), (4, 511), "a whole step below two");
        assert_eq!(most_groups(Split::Single, 256, 1024), (1, 1024));
    }

    #[test]
    fn a_wide_step_pays_from_a_twentieth_on() {
        let steps = |ms| WideSteps { rows: 512, products_ms: ms };
        assert!((steps([380.0, 330.0]).gain() - 0.1515).abs() < 1e-3);
        assert!(steps([380.0, 330.0]).pay(1000.0));
        assert!(!steps([380.0, 370.0]).pay(1000.0));
        assert!(!steps([380.0, 380.0]).pay(1000.0));
        // An RTX 3060 with a 30B: 1024 rows take 1475 ms, 768 more than a second.
        assert!((steps([787.0, 737.7]).wide_ms() - 1475.4).abs() < 1e-6);
        assert!(!steps([787.0, 737.7]).pay(1000.0));
        assert!(steps([787.0, 737.7]).pay(1200.0));
    }
}
