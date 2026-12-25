//! How wide the steps are that one device reads a prompt in.
//!
//! The tile kernels are as fast a row at 512 rows as at any more, so a wider step only takes
//! memory ([`super::Options::max_rows`]). The kernels that decode every weight once a launch
//! (`ares_cuda::Kernels::measure_gangs`) are faster the wider the step is. They exist for the
//! weight types without a device layout, so what a step of [`WIDE_ROWS`] rows gains is a matter
//! of the file and the card: 13 % of the products of Muse Glimmer in `IQ2_XXS` on an RTX 4070,
//! nothing for a file of `Q4_K`. [`wide_steps`] measures it before the model is planned, and the
//! plan takes the memory where it pays and is there.
//!
//! Only for a model on one device: the devices of a split work on groups of
//! [`super::Options::pipeline_rows`] rows, too few for these kernels.

use ares_gpu::{GangAsk, Gpu, Kernels as _};
use ares_runtime::ModelError;

use super::choose::{MatrixShape, gang_buffer};
use super::plan::Estimate;
use super::tensors::MixerTensors;

/// The rows of a wide step. Twice as many again read Muse Glimmer 2 % faster on an RTX 4070 and
/// take three times the memory.
pub const WIDE_ROWS: u32 = 1024;
/// The least part of the weights that types with such kernels must have for the measurement to be
/// made: with less, a product a third faster would not make [`WORTH`].
const LEAST_PART: f64 = 0.125;
/// The least gain in the time of the products a row that is worth the memory of a wide step.
const WORTH: f64 = 0.05;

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

    /// Whether that is worth a wide step's memory where there is room for it.
    pub fn pay(&self) -> bool {
        self.gain() >= WORTH
    }
}

/// The matrices that multiply every row of a prompt, on a device that holds the whole model.
fn matrices(estimate: &Estimate<'_>) -> Vec<MatrixShape> {
    let mut all = Vec::new();
    for layer in &estimate.tensors().layers {
        let ffn = &layer.ffn;
        let mut of = vec![&ffn.gate, &ffn.up, &ffn.down];
        match &layer.mixer {
            MixerTensors::Recurrent(r) => of.extend([&r.qkv, &r.gate, &r.beta, &r.alpha, &r.out]),
            MixerTensors::Attention(a) => {
                of.extend([&a.q, &a.k, &a.v, &a.out]);
                of.extend(a.gate.own());
            }
        }
        all.extend(of.into_iter().map(|m| (m.ty(), m.rows() as u32, m.cols() as u32)));
    }
    all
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
    let weights = |shape: &MatrixShape| f64::from(shape.1) * f64::from(shape.2);
    let gang = |shape: &&MatrixShape| B::Kernels::has_gang(device, shape.0);
    let total: f64 = all.iter().map(weights).sum();
    let served: f64 = all.iter().filter(gang).map(weights).sum();
    if rows >= WIDE_ROWS || served < LEAST_PART * total || total == 0.0 {
        return Ok(None);
    }
    let kernels = B::Kernels::load(device)?;
    let mut types: Vec<_> = all.iter().filter(gang).map(|shape| shape.0).collect();
    types.sort_by_key(|ty| ty.name());
    types.dedup();
    for ty in types {
        kernels.measure_prefill_path(ty)?;
    }
    let buffer = gang_buffer::<B>(&all, WIDE_ROWS);
    let found = kernels.measure_gangs(GangAsk { shapes: &all, max_rows: WIDE_ROWS, buffer })?;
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
    fn a_wide_step_pays_from_a_twentieth_on() {
        let steps = |ms| WideSteps { rows: 512, products_ms: ms };
        assert!((steps([380.0, 330.0]).gain() - 0.1515).abs() < 1e-3);
        assert!(steps([380.0, 330.0]).pay());
        assert!(!steps([380.0, 370.0]).pay());
        assert!(!steps([380.0, 380.0]).pay());
    }
}
