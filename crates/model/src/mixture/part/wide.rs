//! Steps wider than the decode kernels take: slices of a prompt.
//!
//! A step of up to [`MAX_BATCH`] rows runs as the module above describes. A wider
//! one runs the same layers with the kernels that take any number of rows:
//!
//! - **Dense products** go through the tile kernels (`Kernels::product`) in the form of
//!   activations the device and the matrix type ask for ([`ActivationForm`]): the int8
//!   rows the fused kernels already write, or f16 rows converted from their f32
//!   section. The float matrices (the mixers', the router, the projections of the indexer
//!   and of the n-gram block, the recurrent gates) take the float tile kernels: their input
//!   is converted to f16 for the product (they read the f32 values a fused kernel wrote,
//!   whatever form the quantized matrices take) and the sums are f32. A matrix with a weight
//!   that f16 cannot hold ([`Mat::range`], read when the model was loaded), or a width the
//!   tile kernels do not take, is multiplied by the decode kernel eight rows at a time, the
//!   chunks spread over four streams. A product with few rows of weights (the router's, the
//!   mixers' `down`) is cut along K where the backend does that
//!   ([`Part::wide_float_in_parts`]): its tiles alone leave a device idle. A wide step reads its
//!   stream mixers with separate kernels and not with the fused read (the fused one is made for
//!   a few rows), on CUDA those of [`Part::wide_read`]. A mixer that shares the layer pushes the
//!   mixed input to its worker as f32 rows with a flag per row, and the worker prepares it
//!   ([`Part::prepare_arrival`]).
//! - **Steps of 9 to 32 rows** multiply each dense matrix that gains by it in one launch of
//!   kernels that read and decode it once, as it streams (`Kernels::matvec_rows`): the tile
//!   kernels take as long for 9 rows as for 64 ([`Part::in_one_launch`]).
//! - **The router** is such a float product and picks for every row
//!   ([`ExpertKernels::pick_rows`]): it leaves the ids and weights of the picks, not the
//!   groups of the decode kernels, which hold eight rows.
//! - **The routed experts** run on the many-row kernels ([`ExpertRowKernels`]) in rounds.
//!   Those kernels do not wait on the device for an expert that has no slot, so the host
//!   takes part in every layer: the first round computes the experts that are in a slot
//!   when the layer is enqueued (the host gives their addresses, [`Part::experts_round`]);
//!   the host reads the picks (they reach it as the record of the decode kernels does),
//!   brings the experts that were missing and gives a table of just those for the next
//!   round, which adds to the same sums. The plan is made once per layer.
//! - **The routed experts' sums** are fixed point (`ExpertShape::rows_sum_bytes`): the rounds
//!   add to them with `red.add` and the CPU's sums are added as they come
//!   ([`Part::add_cpu_sums`]), and integers come to the same bits in any order. At the end of
//!   the layer ([`Part::fold_experts`]) each row's sum is rounded once and added to the
//!   layer's output, which holds the shared expert's. So a row's output does not depend on the
//!   schedule of the kernels, on which round computed which expert, or on when the CPU's
//!   sums came: the 35B carried the last bits that the order of f32 adds changed over a prompt
//!   of a few thousand rows to another first token (#362). What the CPU computes is its own
//!   arithmetic (int8 activations, as the decode kernels), so a step in which the CPU takes
//!   experts depends on which it takes.

use ares_gpu::{ExpertShape, PrefillChoice, PrefillPath};
use ares_quant::act;

use super::pass::ChunkSums;
use super::{
    ActivationForm, DevicePtr, DeviceWeights, FfnW, Frame, GgmlType, LayerW, MAX_BATCH, Mat,
    MixerW, ModelError, MoeW, Options, Part, Phase, Precision, Role, StepEnv, StreamMixerW,
    WeightLayout, invalid,
};
use crate::blocks::mixer::{MixerWeights, Product, Read, Wide};
use crate::mixture::backend::prelude::*;
use ares_gpu::Cuda;

/// Address tables alive at once: the round being computed and the one prepared next.
pub(super) const ROUNDS: u64 = 2;

/// The most page-locked bytes for the activations of a wide step as the CPU reads them: they
/// decide how many rows a step may have in which the CPU computes misses ([`Options::wide_cpu_rows`]),
/// 32 768 rows of 768 values.
pub(crate) const CPU_ACT_BYTES: u64 = 32 << 20;

/// The most rows whose sums the CPU gives back in one piece: the page-locked buffer holds two
/// pieces, the device one.
pub(super) const SUMS_ROWS: u32 = 1024;

/// Page-locked bytes for the CPU's part of wide steps of up to `rows` rows of `n` values, and of steps
/// beside a paused pass ([`act_room`]): the rows' activations as the CPU reads them (int8 codes and
/// their scales) and two pieces of `piece` rows of their sums.
pub(super) fn cpu_host_bytes(n: u64, rows: (u32, u32), piece: u32) -> u64 {
    (act_room(n as usize, rows) as u64).next_multiple_of(64) + 2 * u64::from(piece) * n * 4
}

/// Page-locked bytes for the activations of a wide step or a pass of up to `rows` rows of `n` values as
/// the CPU reads them, and behind them for those of a step of up to `beside` rows between the pieces
/// of a paused pass ([`Part::cpu_act_base`]).
fn act_room(n: usize, (rows, beside): (u32, u32)) -> usize {
    let bytes = |rows: u32| ares_runtime::expert_store::cpu::act_bytes(n, rows as usize);
    bytes(rows).next_multiple_of(64) + bytes(beside)
}

/// Bytes of the record of a wide step: a header, then the ids and the weights of the picks.
/// It is what the router leaves on the device and what reaches the host.
pub(super) fn record_bytes(shape: &ExpertShape, rows: u32) -> u64 {
    16 + 8 * u64::from(shape.top_k) * u64::from(rows)
}

/// Bytes of the plan of the widest step: the smallest tile has the most items.
pub(super) fn plan_bytes(shape: &ExpertShape, rows: u32) -> u64 {
    shape.rows_plan_bytes(rows, ares_gpu::ROWS_TILES[0])
}

/// Bytes of the scratch that holds the f16 form of the input of a float product
/// ([`Part::wide_product`]) for steps of up to `max_rows` rows: of the widest input a float
/// matrix reads, which is the normalized streams (`wide` values) on a part that has them and
/// the mixed input (`n` values) on a worker. CUDA's rows are at a pitch, so its size holds
/// Vulkan's dense rows as well.
pub(super) fn float_f16_bytes(streams: bool, wide: u64, n: u64, max_rows: u32) -> u64 {
    ares_cuda::Kernels::prefill_activation_bytes(
        PrefillPath::F16,
        float_width(streams, wide, n),
        max_rows,
    )
}

/// The widest input the scratch of [`float_f16_bytes`] holds.
fn float_width(streams: bool, wide: u64, n: u64) -> u32 {
    (if streams { wide.max(n) } else { n }) as u32
}

/// Where the f32 values of `rows` rows of `n_in` activations begin
/// ([`act::Layout::values_at`]).
fn f32_section(n_in: u32, rows: u32) -> u64 {
    act::Layout::of(u64::from(n_in) * u64::from(rows)).values_at
}

/// A layer of a wide step whose experts the host is bringing.
#[derive(Clone, Copy, Debug)]
struct Layer {
    /// Its number among the part's layers with experts.
    index: usize,
    tile: u32,
    rounds: u32,
    /// The rows' sums were added to the layer's output ([`Part::fold_experts`]).
    folded: bool,
}

/// What a part needs for wide steps.
pub(super) struct State<B: MixtureGpu = Cuda> {
    pub(super) kernels: B::ExpertRowKernels,
    precision: Precision,
    /// The form of the activations each quantized dense type reads, and whether any reads
    /// f16 and any int8.
    forms: Vec<(GgmlType, ActivationForm)>,
    f16: bool,
    int8: bool,
    /// Up to how many rows a quantized matrix may be multiplied in one launch of the kernels for
    /// a few more rows than a decode step's, which read int8 rows.
    few_int8: u32,
    /// The widest input of a float product the scratch for its f16 form holds.
    float_width: u32,
    /// The address tables of a layer as the host wrote them: per layer
    /// [`ROUNDS`] of them, in page-locked memory the copies read.
    staging: B::PinnedBuffer,
    /// Recorded behind the latest round of experts.
    done: B::Event,
    layer: Option<Layer>,
    /// Streams that run the chunks of eight rows of a float product side by side: such a
    /// kernel has a few dozen blocks, so one after the other they leave the device idle.
    helpers: Vec<B::Stream>,
    /// Recorded on the step's stream before the helpers start, and on each helper behind
    /// its chunks.
    fork: B::Event,
    joins: Vec<B::Event>,
    /// The CPU's part of wide steps of up to `cpu_rows` rows (0: none): the mixed input of
    /// a layer's rows as the CPU reads it, copied when the layer is enqueued, and the sums
    /// the host gives back, in two pieces of `sums_rows` rows that take turns, in page-locked
    /// memory; the events behind the copies.
    cpu_rows: u32,
    sums_rows: u32,
    host_act: B::PinnedBuffer,
    host_sums: B::PinnedBuffer,
    act_ready: B::Event,
    act_copied: B::Event,
    sums_copied: [B::Event; 2],
    /// A copy of the mixed input was enqueued for the layer being computed; where it lies in
    /// `host_act` ([`Part::cpu_act_base`]); which of the two pieces is written next, and whether
    /// each was copied since the host last wrote it.
    act_pending: bool,
    act_base: usize,
    /// For a test ([`Part::hold_copies`]): those rows as the step's stream left them, of the pass and of
    /// a step beside it, in the layout of the copy, on the device: a second copy to the host would wait
    /// behind the ones the test holds back.
    act_checked: Option<[B::DeviceBuffer; 2]>,
    sums_half: usize,
    sums_pending: [bool; 2],
}

/// Streams the chunks of a float product are spread over.
const HELPERS: usize = 4;

/// The ggml types of the quantized dense matrices that read prepared rows in wide steps: one
/// form of the rows serves all of them, so every one of them has a say in it (the recurrent
/// gates and the indexer's projections included, which most files store as floats).
fn dense_types<B: MixtureGpu>(w: &DeviceWeights<B>) -> Vec<GgmlType> {
    let mut types = Vec::new();
    for layer in &w.layers {
        match &layer.core {
            MixerW::Recurrent(r) => {
                types.extend(r.qkv.matrices().iter().map(|m| m.ty));
                types.extend([r.z.ty, r.alpha.ty, r.beta.ty, r.out.ty]);
            }
            MixerW::Attention(a) => {
                types.extend([a.q.ty, a.k.ty, a.v.ty, a.out.ty]);
                types.extend(a.indexer.iter().flat_map(|ix| {
                    [Some(ix.q), Some(ix.k), ix.weights].into_iter().flatten().map(|m| m.ty)
                }));
            }
            MixerW::Empty => {}
        }
        let (part, latent) = match &layer.ffn {
            FfnW::Experts(moe) => (moe.shared.as_ref(), moe.latent),
            FfnW::Dense(part) => (Some(part), None),
            FfnW::None => (None, None),
        };
        if let Some(part) = part {
            types.extend(part.gate.map(|gate| gate.ty));
            types.extend([part.up.ty, part.down.ty]);
        }
        types.extend(latent.iter().flat_map(|latent| [latent.down.ty, latent.up.ty]));
    }
    types.retain(|ty| !is_float(*ty));
    types.sort_by_key(|ty| ty.name());
    types.dedup();
    types
}

pub(super) fn is_float(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

impl<B: MixtureGpu> State<B> {
    /// The state for wide steps of a part.
    pub(super) fn open(
        device: &B::Device,
        kernels: &B::Kernels,
        w: &DeviceWeights<B>,
        opts: &Options,
        frame: &Frame,
    ) -> Result<Self, ModelError> {
        let rows = B::ExpertRowKernels::load(device, kernels).map_err(|e| {
            invalid(format!("steps of {} rows need the many-row kernels: {e}", opts.max_rows))
        })?;
        for layer in &w.layers {
            let checked = layer.ffn.moe().map_or(Ok(()), |moe| moe.shape.check_rows());
            checked.map_err(|e| {
                invalid(format!("steps of {} rows, layer {}: {e}", opts.max_rows, layer.layer))
            })?;
        }
        let shapes: Vec<ExpertShape> = w.moes().map(|moe| moe.shape).collect();
        rows.prepare(&shapes)?;
        let types = dense_types(w);
        // The path of the tile kernels each quantized dense type takes (the float
        // matrices take the f16 path of `Part::wide_float`), measured on the device. The
        // weights are on the device already: where the probe finds no room for its
        // matrix, the type keeps the rule of a type that was not measured.
        if opts.precision == Precision::Fast {
            for ty in &types {
                if !is_float(*ty) && kernels.has_prefill_path(*ty, PrefillPath::F16) {
                    match kernels.measure_prefill_path(*ty) {
                        Err(e) if e.is_out_of_memory() => {}
                        other => {
                            other?;
                        }
                    }
                }
            }
        }
        // A form of activations per type, the one the options' precision gives it (the
        // faster path where it is measured, as the 27B's chooser takes per matrix). Where the
        // types differ, the fused kernels that write the input of a product write both forms
        // ([`Part::wide_f16`], [`Part::wide_int8`]).
        let forms = types
            .iter()
            .map(|ty| {
                kernels
                    .activation_form(*ty, WeightLayout::File, opts.precision, opts.max_rows)
                    .map(|form| (*ty, form))
                    .map_err(|e| invalid(e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let f16 = forms.iter().any(|(_, form)| *form == ActivationForm::F16);
        let int8 = forms.iter().any(|(_, form)| *form == ActivationForm::Int8);
        kernels.prepare_rows()?;
        let few = types.iter().map(|ty| kernels.rows_in_one_launch(*ty, 1)).max();
        let few_int8 = few.filter(|_| opts.precision == Precision::Fast).unwrap_or(0);
        let layers = shapes.len();
        // The widths the frame sized the scratch of the float products with
        // ([`float_f16_bytes`]): the streams' where the part has the mixers.
        let shape = shapes.first();
        let n = shape.map_or(0, |shape| shape.router_width());
        let width = shape.map_or(0, |shape| shape.n_embd) as usize;
        let streams =
            w.layers.iter().flat_map(LayerW::stream_mixers).map(|mixer| mixer.down.n_in).max();
        let float_width =
            float_width(streams.is_some(), u64::from(streams.unwrap_or(0)), u64::from(n));
        let cpu_rows = opts.wide_cpu_rows(width as u64);
        let sums_rows = opts.cpu_sums_rows(width as u64);
        let act_bytes = act_room(width, (cpu_rows, opts.cpu_rows_beside(width as u64)));
        Ok(Self {
            precision: opts.precision,
            forms,
            f16,
            int8,
            few_int8,
            cpu_rows,
            host_act: B::PinnedBuffer::new(device, act_bytes.max(16))?,
            sums_rows,
            host_sums: B::PinnedBuffer::new(device, (2 * sums_rows as usize * width * 4).max(16))?,
            act_ready: B::Event::new(device)?,
            act_copied: B::Event::new(device)?,
            sums_copied: [B::Event::new(device)?, B::Event::new(device)?],
            act_pending: false,
            act_base: 0,
            act_checked: None,
            sums_half: 0,
            sums_pending: [false; 2],
            kernels: rows,
            float_width,
            staging: B::PinnedBuffer::new(device, (frame.addr_stage as usize * layers).max(16))?,
            done: B::Event::new(device)?,
            layer: None,
            helpers: (0..HELPERS).map(|_| B::Stream::new(device)).collect::<Result<_, _>>()?,
            fork: B::Event::new(device)?,
            joins: (0..HELPERS).map(|_| B::Event::new(device)).collect::<Result<_, _>>()?,
        })
    }

    /// The path of the tile kernels each quantized dense type of the part takes in wide
    /// steps, as measured when the state was opened (or the kept rule, where the probe
    /// found no room).
    pub(super) fn paths(&self, kernels: &B::Kernels) -> Vec<PrefillChoice> {
        self.forms
            .iter()
            .filter(|(ty, _)| !is_float(*ty) && kernels.has_prefill_path(*ty, PrefillPath::F16))
            .filter_map(|(ty, _)| kernels.prefill_choice(*ty).ok())
            .collect()
    }
}

impl<B: MixtureGpu> Part<B> {
    /// Whether the dense products of a step of `rows` rows run on the tile kernels.
    pub(super) fn is_wide(rows: u32) -> bool {
        rows > MAX_BATCH
    }

    /// Whether a product of a wide step of `rows` rows reads the outputs of the recurrent and
    /// attention blocks and of the shared expert, and the mixed input, in f16: they are
    /// prepared in that form too.
    pub(super) fn wide_f16(&self, rows: u32) -> bool {
        Self::is_wide(rows) && self.wide_state.as_ref().is_some_and(|w| w.f16)
    }

    /// Whether a product of a step of `rows` rows reads those outputs as int8 rows: every
    /// product of a decode step does, a product of a wide step where its type's form is int8.
    pub(super) fn wide_int8(&self, rows: u32) -> bool {
        !Self::is_wide(rows)
            || self.wide_state.as_ref().is_none_or(|w| w.int8 || !w.f16 || rows <= w.few_int8)
    }

    /// Whether the product of a wide step of `rows` rows with `m` is one launch of the kernels for
    /// a few more rows than a decode step's (`ares_gpu::Kernels::matvec_rows`): the tile kernels
    /// take as long for 9 rows as for 64.
    fn in_one_launch(&self, m: &Mat, rows: u32) -> bool {
        let fast = self.wide_state.as_ref().is_some_and(|w| w.precision == Precision::Fast);
        let whole = m.n_in.is_multiple_of(m.ty.block_values().max(32));
        fast && whole && rows <= self.kernels.rows_in_one_launch(m.ty, m.n_out)
    }

    /// Whether a product of a step of `rows` rows with `m` reads its rows in the int8 layout: for
    /// the codes ([`Part::wide_int8`]), or with a float matrix for the f32 values behind them,
    /// which nothing else writes where every quantized matrix of the part reads f16 rows.
    pub(super) fn reads_int8(&self, rows: u32, m: &Mat) -> bool {
        self.wide_int8(rows) || is_float(m.ty)
    }

    /// `y = m x` for the `rows` rows of a wide step. `act` is the rows in the int8 layout
    /// (the layout of `Kernels::quantize_activations`, with the f32 values as its last
    /// section) that a fused kernel wrote: the buffer of the mixed input or the one of the
    /// quantized outputs.
    ///
    /// # Safety
    ///
    /// As [`Part::product`].
    pub(super) unsafe fn wide_product(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let wide =
            self.wide_state.as_ref().ok_or_else(|| invalid("a wide step without wide state"))?;
        if self.in_one_launch(m, rows) {
            let (w, k) = (self.w.mat(m), &self.kernels);
            // SAFETY: the caller's guarantee: `act` holds the int8 layout of the rows with their
            // f32 values ([`Part::reads_int8`]).
            unsafe { k.matvec_rows(stream, m.ty, w, act, y, m.n_in, m.n_out, rows)? };
            return Ok(());
        }
        if is_float(m.ty) {
            // SAFETY: the caller's guarantee.
            return unsafe { self.wide_float(stream, m, act, y, rows) };
        }
        let s = self.f.s;
        // A type no dense matrix of the vote has reads what every product can.
        let fallback = if wide.f16 { ActivationForm::F16 } else { ActivationForm::Int8 };
        let form = wide.forms.iter().find(|(ty, _)| *ty == m.ty).map_or(fallback, |(_, f)| *f);
        let input = match form {
            ActivationForm::Int8 => act,
            ActivationForm::F16 if act == self.at(s.m) || act == self.at(s.early) => {
                self.at(s.mixed_f16)
            }
            ActivationForm::F16 if act == self.at(s.act) => self.at(s.out_f16),
            ActivationForm::F16 => return Err(invalid("a wide product of an unprepared input")),
        };
        // SAFETY: the matrix is in the arena as the file stores it; the rows were prepared
        // in the form the product reads.
        unsafe {
            self.kernels.product(
                stream,
                m.ty,
                WeightLayout::File,
                wide.precision,
                self.w.mat(m),
                input,
                y,
                m.n_in,
                m.n_out,
                rows,
            )?;
        }
        Ok(())
    }

    /// [`Part::wide_product`] for a float matrix (F32, F16, BF16), and for every matrix the
    /// step multiplies with unquantized values whatever its type ([`Part::exact_product`]):
    /// it reads the f32 section of the rows, on the tile kernel of the matrix's type with the
    /// rows converted to f16 into a scratch of this product's own ([`Part::float_tiles`]), or
    /// where that is not possible on the decode kernel ([`Part::float_chunks`]).
    ///
    /// # Safety
    ///
    /// As [`Part::product`].
    pub(super) unsafe fn wide_float(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        if is_float(m.ty) && self.in_one_launch(m, rows) {
            let (w, k) = (self.w.mat(m), &self.kernels);
            // SAFETY: the caller's guarantee; it reads the rows' f32 values.
            unsafe { k.matvec_rows(stream, m.ty, w, act, y, m.n_in, m.n_out, rows)? };
            return Ok(());
        }
        let Some(path) = self.float_tiles(m)? else {
            // SAFETY: the caller's.
            return unsafe { self.float_chunks(stream, m, act, y, rows) };
        };
        // SAFETY: the caller's; the f16 rows are the ones prepared here.
        unsafe {
            let f16 = self.prepare_float(stream, m, act, rows)?;
            let w = self.w.mat(m);
            self.kernels.matmul(stream, m.ty, path, w, f16, y, m.n_in, m.n_out, rows)?;
        }
        Ok(())
    }

    /// [`Part::wide_float`] for a matrix with few rows, with its sums made in parts
    /// (`ares_cuda::Kernels::matmul_parts`) at `parts`, scratch of [`Part::parts_fit`]'s size that
    /// nothing else of the step holds then, and added into `y`.
    ///
    /// # Safety
    ///
    /// As [`Part::product`].
    unsafe fn wide_float_in_parts(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        parts: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let path = self
            .float_tiles(m)?
            .filter(|_| B::Kernels::product_pieces(m.n_in, m.n_out) > 1 && self.parts_fit(m));
        let Some(path) = path else {
            // SAFETY: the caller's.
            return unsafe { self.wide_float(stream, m, act, y, rows) };
        };
        // SAFETY: the caller's; the parts lie in the scratch (`parts_fit`).
        unsafe {
            let f16 = self.prepare_float(stream, m, act, rows)?;
            let (w, k) = (self.w.mat(m), &self.kernels);
            let pieces =
                k.matmul_parts(stream, m.ty, path, w, f16, parts, m.n_in, m.n_out, rows)?;
            k.sum_pieces(stream, parts, y, rows * m.n_out, pieces)?;
        }
        Ok(())
    }

    /// Whether the parts of a product with `m` fit the scratch of the mixers' gate
    /// ([`frame::parts_width`] values a row).
    fn parts_fit(&self, m: &Mat) -> bool {
        let pieces = u64::from(B::Kernels::product_pieces(m.n_in, m.n_out));
        pieces * u64::from(m.n_out) <= self.parts_width
    }

    /// The path of the tile kernels a wide step's product with `m` and unquantized rows takes:
    /// the sums are f32 ([`PrefillPath::F16`]) whatever the
    /// step's precision is: the path with f16 sums loses a row of small weights among larger
    /// ones (the recurrent gates have such rows), and with it the made-up model's layers
    /// were up to four times as far from the reference (`tests/qwen4exp_device.rs`,
    /// `every_layer_of_wide_steps_matches_the_reference`). `None` for a matrix with a weight
    /// beyond f16 ([`Mat::range`]), or of a width the tile kernel or the scratch of the f16 rows
    /// does not take.
    fn float_tiles(&self, m: &Mat) -> Result<Option<PrefillPath>, ModelError> {
        let wide =
            self.wide_state.as_ref().ok_or_else(|| invalid("a wide step without wide state"))?;
        let multiple = B::Kernels::matmul_input_multiple(m.ty);
        let tile = m.n_in.is_multiple_of(multiple) && m.n_in <= wide.float_width;
        Ok(m.range.path(tile.then_some(PrefillPath::F16)))
    }

    /// Converts the f32 section of the rows at `act` to the f16 rows a product with `m` on the
    /// tile kernels reads, in the scratch only the float products use, and gives where.
    ///
    /// # Safety
    ///
    /// As [`Part::product`]; the rows are no wider than the scratch ([`Part::float_tiles`]).
    unsafe fn prepare_float(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        rows: u32,
    ) -> Result<DevicePtr, ModelError> {
        let f16 = self.at(self.f.s.float_f16);
        let values = act.offset(f32_section(m.n_in, rows));
        // SAFETY: the rows are inside the caller's buffer; the scratch holds the f16 form of
        // `float_width` values a row.
        unsafe {
            self.kernels.prepare_prefill_activations(
                stream,
                PrefillPath::F16,
                values,
                f16,
                m.n_in,
                rows,
            )?;
        }
        Ok(f16)
    }

    /// A float product of a wide step by the decode kernel that reads unquantized rows
    /// ([`Kernels::matvec_exact`]), which computes with the weights as stored: eight rows at
    /// a time, the chunks spread over the helper streams.
    ///
    /// # Safety
    ///
    /// As [`Part::product`].
    unsafe fn float_chunks(
        &self,
        stream: &B::Stream,
        m: &Mat,
        act: DevicePtr,
        y: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let w = self.w.mat(m);
        let wide =
            self.wide_state.as_ref().ok_or_else(|| invalid("a wide step without wide state"))?;
        let row_bytes = 4 * u64::from(m.n_in);
        wide.fork.record(stream)?;
        for helper in &wide.helpers {
            helper.wait_event(&wide.fork)?;
        }
        let (mut first, mut next) = (0, 0);
        while first < rows {
            let k = (rows - first).min(MAX_BATCH);
            let chunk = act.offset(
                f32_section(m.n_in, rows) + row_bytes * u64::from(first) - f32_section(m.n_in, k),
            );
            let at = y.offset(4 * u64::from(first) * u64::from(m.n_out));
            // SAFETY: the chunk's rows are inside the caller's buffers, which nothing on
            // the step's stream touches until the helpers have been waited for.
            unsafe {
                let helper = &wide.helpers[next];
                self.kernels.matvec_exact(helper, m.ty, w, chunk, at, m.n_in, m.n_out, k)?;
            }
            first += k;
            next = (next + 1) % wide.helpers.len();
        }
        for (helper, join) in wide.helpers.iter().zip(&wide.joins) {
            join.record(helper)?;
            stream.wait_event(join)?;
        }
        Ok(())
    }

    /// The read of a stream mixer in a wide step on a backend with the kernels for it
    /// ([`crate::blocks::mixer::Mixer::wide_read`]). The normed streams' f16 rows lie in the scratch
    /// of the float products, the low-rank values' in that of the normed streams' int8 rows,
    /// which no such step writes, and the parts of `down` in that of the gate, which `up` writes
    /// once they are read, where its product does not take the mean along
    /// ([`ares_gpu::MixerKernels::mixes_in_up`]). The normed streams' f32 values are made where `down` or `inject` has
    /// a LoRA delta, or `down` is no product of the tile kernels.
    ///
    /// # Safety
    ///
    /// As [`Part::read`]'s chain of separate kernels.
    pub(super) unsafe fn wide_read(
        &self,
        stream: &B::Stream,
        mixer: &StreamMixerW,
        weights: &MixerWeights,
        read: &Read,
    ) -> Result<(), ModelError> {
        let (s, rows) = (self.f.s, read.rows);
        let xn = self.act_values(s.xn, self.wide, rows);
        let lora = |m: &Mat| m.lora != crate::pipeline::weights::NO_LORA;
        let exact = lora(&mixer.down)
            || mixer.inject.as_ref().is_some_and(lora)
            || self.float_tiles(&mixer.down)?.is_none();
        // A LoRA delta of `up` is added to its product before the mean, and a weight beyond f16
        // needs the kernel that reads the weights as stored.
        let sizes = (self.mixer.hc, self.n, self.rank);
        let mix_in_up = !lora(&mixer.up)
            && self.float_tiles(&mixer.up)? == Some(PrefillPath::F16)
            && self.q4.mixer.mixes_in_up(mixer.up.ty, sizes);
        let buffers = Wide {
            xn16: self.at(s.float_f16),
            xn: exact.then_some(xn),
            parts: self.at(s.gate),
            lo: self.act_values(s.lo, self.rank, rows),
            lo16: self.at(s.xn),
            gate: self.at(s.gate),
            mix_in_up,
        };
        let product = |which: Product, input: DevicePtr, output: DevicePtr| {
            // The rows' f32 values, as the last section of activations.
            let (m, act, width) = match which {
                Product::Down => (&mixer.down, s.xn, self.wide),
                Product::Up => (&mixer.up, s.lo, self.rank),
                Product::Inject => {
                    let m = mixer.inject.as_ref().ok_or_else(|| invalid("no inject"))?;
                    (m, s.xn, self.wide)
                }
            };
            let values = self.act_values(act, width, rows);
            let mut pieces = 1;
            // SAFETY: the read's; the rows at `input` are the f16 form of the f32 values, and
            // the parts of `down` fit the gate's scratch (checked).
            unsafe {
                match (which, self.float_tiles(m)?) {
                    // The kernel before multiplied its weights.
                    (Product::Inject, _) => {}
                    (Product::Down, Some(path)) if self.parts_fit(m) => {
                        let (w, k) = (self.w.mat(m), &self.kernels);
                        pieces = k.matmul_parts(
                            stream, m.ty, path, w, input, output, m.n_in, m.n_out, rows,
                        )?;
                    }
                    (_, Some(path)) => {
                        let (w, k) = (self.w.mat(m), &self.kernels);
                        k.matmul(stream, m.ty, path, w, input, output, m.n_in, m.n_out, rows)?;
                    }
                    (_, None) => self.float_chunks(stream, m, self.at(act), output, rows)?,
                }
                // Into the first part, where there are several.
                self.lora_add(stream, m, values, output, rows)?;
            }
            Ok(pieces)
        };
        // SAFETY: the caller's.
        unsafe {
            self.mixer.wide_read::<B>(
                &self.q4.mixer,
                stream,
                weights,
                self.r(),
                read,
                &buffers,
                &product,
            )
        }
    }

    /// Prepares the mixed input a mixer pushed (f32 rows) in the int8 layout the products
    /// and the router read; a worker does it after its wait, which is the launch before.
    pub(super) fn prepare_arrival(&self, stream: &B::Stream, rows: u32) -> Result<(), ModelError> {
        if !Self::is_wide(rows) {
            return Ok(());
        }
        let s = self.f.s;
        // SAFETY: `m_raw` holds the rows once the wait before has run; `m` is scratch of
        // this part.
        unsafe {
            self.kernels.prepare_prefill_activations(
                stream,
                ares_gpu::PrefillPath::Int8,
                self.at(s.m_raw),
                self.at(s.m),
                self.n,
                rows,
            )?;
        }
        Ok(())
    }

    /// Converts the mixed input of a half block to f16 where the products read that.
    ///
    /// # Safety
    ///
    /// The mixed input must be at `m` in scratch.
    pub(super) unsafe fn prepare_mixed(
        &self,
        stream: &B::Stream,
        rows: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.prepare_rows(stream, self.at(self.f.s.m), rows) }
    }

    /// [`Part::prepare_mixed`] of the rows of activations at `act`: the mixed input, or what router
    /// and experts read in front of the layer's mixer (`Scratch::early`). The f16 form of either
    /// lies in the same place.
    ///
    /// # Safety
    ///
    /// `act` holds the activations of `rows` rows of the model's width.
    unsafe fn prepare_rows(
        &self,
        stream: &B::Stream,
        act: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        if !self.wide_f16(rows) {
            return Ok(());
        }
        let s = self.f.s;
        let values = act.offset(f32_section(self.n, rows));
        // SAFETY: the rows were written by the read before.
        unsafe {
            self.kernels.prepare_activations(
                stream,
                ActivationForm::F16,
                values,
                self.at(s.mixed_f16),
                self.n,
                rows,
            )?;
        }
        Ok(())
    }

    /// The first stage of the routed experts of a wide step in the part's `i`-th layer with
    /// experts: a part that routes runs the router and leaves the picks with the host (the board).
    /// The shared expert follows ([`Part::shared_wide`]), which a worker has computed here; the
    /// experts themselves run in [`Part::experts_round`].
    pub(super) fn route_wide(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        w: &MoeW,
    ) -> Result<(), ModelError> {
        let stream = env.stream;
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        // What the router and the experts read.
        let m = self.router_rows(i, rows, w.early.is_some());
        let tile = B::ExpertRowKernels::tile_for(&w.shape, rows);
        let wide =
            self.wide_state.as_mut().ok_or_else(|| invalid("a wide step without wide state"))?;
        wide.layer = Some(Layer { index: i, tile, rounds: 0, folded: false });
        // SAFETY: scratch and weights of this part, sized for the most rows; the mixed
        // input is the fused read's.
        unsafe {
            self.prepare_rows(stream, m, rows)?;
            let input = match &w.latent {
                Some(latent) => {
                    let act = self.at(s.z_act);
                    self.enter_experts(stream, latent, m, act, rows)?;
                    act
                }
                None => m,
            };
            self.copy_cpu_act(stream, input, rows)?;
            if self.role == Role::Worker {
                // The mixer routes. The worker's output starts from zeros (its exchange
                // cleared it) and the shared expert's is sent on its own, with the gate. In
                // a pass the output waits for the layer's experts, so the shared expert's,
                // scaled by its gate, is in it already, and the experts' input is kept.
                let in_pass = self.pass_record().is_some();
                if let Some(shared) = &w.shared {
                    self.shared(stream, shared, m, self.at(s.ysh), rows)?;
                    if in_pass {
                        let (ysh, gate, out) = (self.at(s.ysh), self.at(s.s), self.at(s.out));
                        self.q4.mixer.gate_scale(stream, ysh, gate, out, rows, self.n)?;
                    }
                    self.mark(stream, Phase::Dense)?;
                }
                if in_pass {
                    self.kernels.prepare_prefill_activations(
                        stream,
                        ares_gpu::PrefillPath::F16,
                        self.experts_input(rows),
                        self.at(s.experts_f16),
                        self.width,
                        rows,
                    )?;
                    self.pass_keep_input(stream, self.at(s.experts_f16), rows)?;
                }
                return self.mark(stream, Phase::Experts);
            }
            let router = w.router.ok_or_else(|| invalid("a layer without its router"))?;
            let bias = w.router_bias.map(|bias| self.w.at(bias));
            let record = self.at(s.rec_full);
            let bytes = record_bytes(&w.shape, rows);
            // The router is a float matrix like the others: `logits[b][e]` is its row `e`
            // times row `b`.
            let router = Mat {
                ty: GgmlType::F32,
                n_in: w.shape.router_width(),
                n_out: w.shape.n_experts,
                at: router,
                layout: ares_gpu::WeightLayout::File,
                range: w.router_range,
                factor: 1.0,
                lora: crate::pipeline::weights::NO_LORA,
            };
            let (logits, parts) = (self.at(s.logits), self.at(s.gate));
            // The mixers are done with their gate.
            self.wide_float_in_parts(stream, &router, m, logits, parts, rows)?;
            if let Some((chunk, row0, chunk_rows)) = self.pass_record() {
                // A micro-batch of a pass: its picks go into its chunk's record, and the
                // experts' input into the chunk's, for the round that runs every chunk.
                let logits = self.at(s.logits);
                self.experts.pick_rows_into(
                    stream, &w.shape, logits, bias, chunk, rows, row0, chunk_rows,
                )?;
                self.routed[i].record(stream)?;
                self.kernels.prepare_prefill_activations(
                    stream,
                    ares_gpu::PrefillPath::F16,
                    self.experts_input(rows),
                    self.at(s.experts_f16),
                    self.width,
                    rows,
                )?;
                self.pass_keep_input(stream, self.at(s.experts_f16), rows)?;
            } else {
                let logits = self.at(s.logits);
                self.experts.pick_rows(stream, &w.shape, logits, bias, record, rows)?;
                self.routed[i].record(stream)?;
                self.side.wait_event(&self.routed[i])?;
                self.side.copy_to_host(self.board.record_dst(i), record, bytes as usize)?;
                self.board.copies_enqueued(i, &self.side)?;
                self.enqueue_wide_prediction(stream, i, m, rows)?;
            }
        }
        self.mark(stream, Phase::Experts)
    }

    /// The shared expert of a wide step in the part's `i`-th layer with experts, on a part that routes
    /// ([`Part::route_wide`], which ran before, or in a pass before the layer's mixers): its output, or
    /// zeros without one, is what the experts' is added to.
    pub(super) fn shared_wide(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        w: &MoeW,
    ) -> Result<(), ModelError> {
        if self.role == Role::Worker {
            return Ok(());
        }
        let (stream, rows, s) = (env.stream, env.record.dims().n_rows, self.f.s);
        // Where the router read in front of the mixer, the half's input is the shared expert's alone.
        let early = w.early.is_some();
        let half = if early { self.at(s.m) } else { self.router_rows(i, rows, false) };
        // SAFETY: as in `route_wide`.
        unsafe {
            if early {
                // The f16 form of the half's input goes where that of the router's rows was.
                self.prepare_rows(stream, half, rows)?;
            }
            if let Some(shared) = &w.shared {
                self.shared_gated(stream, shared, half, rows)?;
            } else {
                stream.fill(
                    self.at(s.out),
                    0,
                    (u64::from(rows) * u64::from(self.n) * 4) as usize,
                )?;
            }
        }
        self.mark(stream, Phase::Dense)
    }

    /// Copies the rows the experts of a wide step read, at `m` as the CPU reads them (the int8
    /// codes and their scales), to page-locked memory, on the side stream behind what wrote it: the
    /// host reads it once the layer's misses are known ([`Part::cpu_act`]). Nothing for a
    /// step of more rows than the CPU takes part in.
    ///
    /// # Safety
    ///
    /// The rows' activations must be at `m` in scratch, written by what is enqueued on
    /// `stream` so far.
    unsafe fn copy_cpu_act(
        &mut self,
        stream: &B::Stream,
        m: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let n = self.width as usize;
        // A micro-batch of a pass copies its rows where they are among the running group's,
        // whose experts the CPU takes part in when the whole pass has few enough rows.
        let (first, all, pass_rows) = self.pass_rows().unwrap_or((0, rows, rows));
        let (base, in_pass) = (self.cpu_act_base(), self.pass_rows().is_some());
        let wide = self.wide_state.as_mut().ok_or_else(|| invalid("no wide state"))?;
        wide.act_pending = false;
        let bytes = ares_runtime::expert_store::cpu::act_bytes(n, all as usize);
        if pass_rows > wide.cpu_rows || base + bytes > wide.host_act.len() {
            return Ok(());
        }
        wide.act_base = base;
        // The codes of the rows, then their scales, each in the layout of all the rows
        // (`ares_runtime::expert_store::cpu::act_bytes`).
        let codes = rows as usize * n;
        let codes_all = all as usize * n;
        if let Some(checked) = &wide.act_checked {
            let to = checked[usize::from(!in_pass)].ptr();
            let scales = codes_all.next_multiple_of(16) + first as usize * n / 32 * 8;
            // SAFETY: the buffer is as long as the page-locked one, and takes the same ranges.
            unsafe {
                stream.copy(to.offset(first as u64 * n as u64), m, codes)?;
                let from = m.offset(codes.next_multiple_of(16) as u64);
                stream.copy(to.offset(scales as u64), from, codes / 32 * 8)?;
            }
        }
        wide.act_ready.record(stream)?;
        self.side.wait_event(&wide.act_ready)?;
        // SAFETY: the buffer holds the codes and scales of the rows from `base` on (checked); the
        // host reads them only between `act_copied` and the next layer's copy, which is enqueued
        // after the host is done with this layer.
        unsafe {
            let host = wide.host_act.as_mut_ptr().add(base);
            self.side.copy_to_host(host.add(first as usize * n), m, codes)?;
            self.side.copy_to_host(
                host.add(codes_all.next_multiple_of(16) + first as usize * n / 32 * 8),
                m.offset(codes.next_multiple_of(16) as u64),
                codes / 32 * 8,
            )?;
        }
        wide.act_copied.record(&self.side)?;
        wide.act_pending = true;
        Ok(())
    }

    /// Where the rows of the running step or pass lie in the page-locked memory the CPU reads their
    /// mixed input from: behind those of a pass that is paused, whose micro-batches before the pause
    /// have left theirs there for the layer it stopped in. (Until 2027-01-01 a short prompt read
    /// between two pieces wrote its rows over them, and the CPU computed the pass's misses from the
    /// short prompt's rows.)
    fn cpu_act_base(&self) -> usize {
        let paused = self
            .paused_rows()
            .filter(|rows| self.wide_state.as_ref().is_some_and(|wide| *rows <= wide.cpu_rows));
        paused.map_or(0, |rows| {
            ares_runtime::expert_store::cpu::act_bytes(self.width as usize, rows as usize)
                .next_multiple_of(64)
        })
    }

    /// The copy of the mixed input that was enqueued last is done with before what is enqueued on
    /// `stream` next: a step begins, which writes its own rows into the scratch the copy reads. It
    /// follows a pass that paused behind a micro-batch, whose copy on the side stream may still wait
    /// for the link behind the experts that are uploaded. (Until 2027-01-01 only the next micro-batch
    /// waited, and the CPU computed the pass's misses from rows the step between had written over.)
    pub(super) fn cpu_act_done(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        self.await_cpu_act(stream)?;
        if let Some(wide) = &mut self.wide_state {
            wide.act_pending = false;
        }
        Ok(())
    }

    /// What is enqueued on `stream` next waits for the copy of the mixed input that was enqueued last
    /// ([`Part::cpu_act`]): the next micro-batch of a pass writes its own where that lies.
    pub(super) fn await_cpu_act(&self, stream: &B::Stream) -> Result<(), ModelError> {
        if let Some(wide) = self.wide_state.as_ref().filter(|wide| wide.act_pending) {
            stream.wait_event(&wide.act_copied)?;
        }
        Ok(())
    }

    /// For a test ([`WorkerLag::Copies`](crate::mixture::WorkerLag::Copies)): what goes to the host on
    /// the side stream next waits behind 256 MiB of copies nobody reads, into the memory of the CPU's
    /// sums, which has none to hold before the copy of the rows they are computed from. From now on
    /// [`Part::cpu_act`] fails where the CPU would read other rows than the device had.
    pub(in crate::mixture) fn hold_copies(&mut self) -> Result<(), ModelError> {
        let wide = self.wide_state.as_mut().ok_or_else(|| invalid("no wide state"))?;
        if wide.act_checked.is_none() {
            let bytes = wide.host_act.len() as u64;
            let buffer = || B::DeviceBuffer::new(&self.device, bytes);
            wide.act_checked = Some([buffer()?, buffer()?]);
        }
        let len = wide.host_sums.len().min(self.scratch.len() as usize);
        for _ in 0..(256usize << 20).div_ceil(len) {
            // SAFETY: both hold `len` bytes; the host writes its sums behind the copies.
            unsafe {
                let to = wide.host_sums.as_ptr().cast_mut();
                self.side.copy_to_host(to, self.scratch.ptr(), len)?;
            }
        }
        Ok(())
    }

    /// Whether the CPU may compute experts of the layer of the wide step being computed:
    /// the step has few enough rows, and the rows' mixed input is being copied for it.
    pub fn cpu_takes_part(&self) -> bool {
        self.wide_state.as_ref().is_some_and(|w| w.act_pending)
    }

    /// The mixed input of the `rows` rows of the layer being computed as the CPU reads it
    /// (`ares_runtime::expert_store::cpu::act_bytes`), once its copy has arrived; `None`
    /// while it is on its way.
    pub fn cpu_act(&self, rows: u32) -> Result<Option<&[u8]>, ModelError> {
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        if !wide.act_pending || rows > wide.cpu_rows {
            return Err(invalid("no copy of the mixed input for the CPU"));
        }
        if !wide.act_copied.is_done()? {
            return Ok(None);
        }
        let bytes = ares_runtime::expert_store::cpu::act_bytes(self.width as usize, rows as usize);
        // SAFETY: the copy has run, nothing writes the buffer before the next layer is
        // enqueued, and it holds `bytes` from there on (`copy_cpu_act`).
        let act =
            unsafe { std::slice::from_raw_parts(wide.host_act.as_ptr().add(wide.act_base), bytes) };
        if let Some(checked) = &wide.act_checked {
            let (from, helper) = (checked[usize::from(!self.in_pass())].ptr(), &wide.helpers[0]);
            let mut had = vec![0u8; bytes];
            helper.wait_event(&wide.act_ready)?;
            // SAFETY: the buffer holds the rows, and `had` is not read before the copy has run.
            unsafe { helper.copy_to_host(had.as_mut_ptr(), from, bytes)? };
            helper.synchronize()?;
            if had != act {
                return Err(invalid("the CPU was given rows that are not the layer's"));
            }
        }
        Ok(Some(act))
    }

    /// Adds `sums`, what the CPU computed for the rows from `first` on of the wide step (a
    /// whole number of rows), to the rows' fixed-point sums of the layer being computed,
    /// behind the rounds enqueued so far: as many of them as the page-locked buffer of the sums
    /// holds. Returns how many rows; 0: the sums before are still on their way from that buffer; ask again.
    pub fn add_cpu_sums(
        &mut self,
        env: &StepEnv<'_, B>,
        first: u32,
        sums: &[f32],
    ) -> Result<u32, ModelError> {
        let stream = env.stream;
        let s = self.f.s;
        let n = self.width as usize;
        let (sum, device_sums) = (self.at(s.experts_sum), self.at(s.cpu_sums));
        let rows = env.record.dims().n_rows as usize;
        let layer = self.wide_state.as_ref().and_then(|w| w.layer);
        let layer = layer.ok_or_else(|| invalid("CPU sums outside a layer of a wide step"))?;
        let shape = self.moe_at(layer.index).shape;
        // The factors of the rows' activations set the fixed point of their sums.
        let (_, factors_at) = B::Kernels::f16_activation_sections(self.width, rows as u32);
        let factors = self.at(s.experts_f16).offset(factors_at);
        // In a pass the rows' sums lie in its chunks.
        let chunks = self.pass_sums();
        let wide = self.wide_state.as_mut().ok_or_else(|| invalid("no wide state"))?;
        // The half of the page-locked buffer that was filled before the last one.
        let half = wide.sums_half;
        if wide.sums_pending[half] && !wide.sums_copied[half].is_done()? {
            return Ok(0);
        }
        if !sums.len().is_multiple_of(n) || first as usize + sums.len() / n > rows {
            return Err(invalid(format!("{} sums from row {first} of {rows}", sums.len())));
        }
        let most = wide.sums_rows.max(1) as usize;
        let sums = &sums[..sums.len().min(most * n)];
        let values = sums.len();
        // SAFETY: a half of the page-locked buffer and the device's hold `sums_rows` rows, and the copy
        // that read this half before has run; the sums hold the step's rows (a
        // chunk of a pass its own).
        unsafe {
            let host = wide.host_sums.as_mut_ptr().add(half * most * n * 4);
            std::ptr::copy_nonoverlapping(sums.as_ptr().cast::<u8>(), host, values * 4);
            stream.copy_from_host(device_sums, host, values * 4)?;
            wide.sums_copied[half].record(stream)?;
            let end = first + (values / n) as u32;
            match chunks {
                Some(chunks) => {
                    for c in chunks {
                        let (from, to) = (first.max(c.first), end.min(c.first + c.rows));
                        if from >= to {
                            continue;
                        }
                        let skip = u64::from(from - c.first);
                        let dst = c.sum.offset(skip * n as u64 * 8);
                        let src = device_sums.offset(u64::from(from - first) * n as u64 * 4);
                        let factors = c.factors.offset(skip * 4);
                        wide.kernels.rows_sum_add(stream, &shape, to - from, factors, dst, src)?;
                    }
                }
                None => {
                    let sum = sum.offset(u64::from(first) * n as u64 * 8);
                    let factors = factors.offset(u64::from(first) * 4);
                    let rows = (values / n) as u32;
                    wide.kernels.rows_sum_add(stream, &shape, rows, factors, sum, device_sums)?;
                }
            }
        }
        wide.sums_pending[half] = true;
        wide.sums_half = 1 - half;
        self.mark(stream, Phase::Experts)?;
        Ok((values / n) as u32)
    }

    /// The address of slot `slot` of the pool of the experts of the part's `i`-th layer that has
    /// any.
    pub fn slot_address(&self, i: usize, slot: u32) -> u64 {
        let bytes = self.moe_at(i).shape.slot_bytes().unwrap_or(0);
        self.expert_at[i].pool.as_raw() + u64::from(slot) * bytes
    }

    /// Computes, for the rows of the wide step, the experts of the part's `i`-th layer with experts
    /// that have an address in `addresses` (one per expert, 0 for none), adding their outputs to
    /// the rows' fixed-point sums, which the first round clears ([`Part::fold_experts`] adds them
    /// to the layer's output). The shared expert was enqueued by [`Part::enqueue_layer`]; the first
    /// round makes the layer's plan from the picks (`record`, the router's record as the host has
    /// it, when this part did not route itself). Every expert is computed in one round only: the
    /// host gives each round the experts the earlier rounds did not have.
    pub fn experts_round(
        &mut self,
        env: &StepEnv<'_, B>,
        i: usize,
        addresses: &[u64],
        record: Option<&[u8]>,
    ) -> Result<(), ModelError> {
        let stream = env.stream;
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        let shape = self.moe_at(i).shape;
        let bytes = 8 * shape.n_experts as usize;
        if addresses.len() != shape.n_experts as usize {
            return Err(invalid(format!(
                "{} addresses for {} experts",
                addresses.len(),
                bytes / 8
            )));
        }
        let tables = self.at(s.addresses);
        let stride = self.f.addr_stage as usize;
        let (staging, device_table, tile, first) = {
            let wide = self.wide_state.as_mut().ok_or_else(|| invalid("no wide state"))?;
            let layer =
                wide.layer.as_mut().filter(|l| l.index == i).ok_or_else(|| {
                    invalid(format!("layer {i} has no experts waiting for a round"))
                })?;
            let table = layer.rounds as usize % ROUNDS as usize;
            let first = layer.rounds == 0;
            layer.rounds += 1;
            // SAFETY: the staging holds `ROUNDS` tables per layer; the copy of a table that
            // was staged before has run (the host waits for each round before the next but
            // one).
            let staging = unsafe { wide.staging.as_mut_ptr().add(i * stride + table * bytes) };
            (staging, tables.offset((table * bytes) as u64), layer.tile, first)
        };
        if self.in_pass() {
            // The rows of a pass are in its chunks: the round runs each of them.
            if first && record.is_none() {
                return Err(invalid("the first round of a pass's layer without its picks"));
            }
            self.pass_round(stream, i, addresses, record.filter(|_| first))?;
            let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
            wide.done.record(stream)?;
            return self.mark(stream, Phase::Experts);
        }
        // SAFETY: the staging and the device table hold `bytes`; scratch is this part's.
        unsafe {
            std::ptr::copy_nonoverlapping(addresses.as_ptr().cast::<u8>(), staging, bytes);
            stream.copy_from_host(device_table, staging, bytes)?;
            let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
            if first {
                stream.fill(self.at(s.experts_sum), 0, shape.rows_sum_bytes(rows) as usize)?;
                let record_at = self.at(s.rec_full);
                if let Some(record) = record {
                    let bytes = record_bytes(&shape, rows) as usize;
                    let record = record.get(..bytes).ok_or_else(|| invalid("a short record"))?;
                    stream.copy_from_host(record_at, record.as_ptr(), bytes)?;
                }
                self.kernels.prepare_prefill_activations(
                    stream,
                    ares_gpu::PrefillPath::F16,
                    self.experts_input(rows),
                    self.at(s.experts_f16),
                    self.width,
                    rows,
                )?;
                wide.kernels.plan_rows(
                    stream,
                    &shape,
                    rows,
                    tile,
                    record_at,
                    self.at(s.plan_rows),
                    env.token,
                )?;
            }
            let table = self.w.experts(self.moe_at(i), device_table);
            wide.kernels.rows_gate_up(
                stream,
                &shape,
                rows,
                tile,
                table,
                self.at(s.plan_rows),
                self.at(s.experts_f16),
                self.at(s.hidden_rows),
            )?;
            wide.kernels.rows_down(
                stream,
                &shape,
                rows,
                tile,
                table,
                self.at(s.plan_rows),
                self.at(s.experts_f16),
                self.at(s.hidden_rows),
                self.at(s.experts_sum),
            )?;
            wide.done.record(stream)?;
        }
        self.mark(stream, Phase::Experts)
    }

    /// Ends the routed experts of the layer of the wide step being computed, once every
    /// round and the CPU's sums are enqueued: adds the rows' fixed-point sums, each rounded
    /// once, to the layer's output (in a pass, each chunk's), behind them on the step's
    /// stream. Nothing for a layer without a round, or one already ended.
    pub fn fold_experts(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let stream = env.stream;
        let rows = env.record.dims().n_rows;
        let s = self.f.s;
        let Some(layer) = self.wide_state.as_ref().and_then(|w| w.layer) else {
            return Ok(());
        };
        if layer.rounds == 0 || layer.folded {
            return Ok(());
        }
        let shape = self.moe_at(layer.index).shape;
        let (out, sum) = (self.at(s.out), self.at(s.experts_sum));
        let (_, factors_at) = B::Kernels::f16_activation_sections(self.width, rows);
        let factors = self.at(s.experts_f16).offset(factors_at);
        let chunks = self.pass_sums();
        if let Some(layer) = self.wide_state.as_mut().and_then(|wide| wide.layer.as_mut()) {
            layer.folded = true;
        }
        let chunks = chunks
            .unwrap_or_else(|| vec![ChunkSums { span: 0, first: 0, rows, sum, out, factors }]);
        let latent = self.moe_at(layer.index).latent;
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        // SAFETY: the sums and the outputs hold the step's rows (a chunk of a pass its own),
        // the activations their factors, and every add to the sums is enqueued before this
        // on the stream.
        unsafe {
            for c in chunks {
                let Some(latent) = &latent else {
                    wide.kernels.rows_sum_fold(stream, &shape, c.rows, c.factors, c.out, c.sum)?;
                    continue;
                };
                // The norm and the way back to the model's width, for as many rows at a time as
                // the scratch holds.
                let (z, width, n) = (self.at(s.z), u64::from(self.width), u64::from(self.n));
                let (most, lora_row) = (self.scratch_rows(), self.lora_row.get());
                for first in (0..c.rows).step_by(most as usize) {
                    let (rows, at) = (most.min(c.rows - first), u64::from(first));
                    let (sum, factors) = (c.sum.offset(at * width * 8), c.factors.offset(at * 4));
                    stream.fill(z, 0, rows as usize * width as usize * 4)?;
                    wide.kernels.rows_sum_fold(stream, &shape, rows, factors, z, sum)?;
                    self.lora_row.set(c.span + first);
                    self.leave_experts(stream, latent, z, c.out.offset(at * n * 4), rows)?;
                }
                self.lora_row.set(lora_row);
            }
        }
        self.mark(stream, Phase::Experts)
    }

    /// Whether the rounds of experts enqueued so far have run on the device.
    pub fn rounds_done(&self) -> Result<bool, ModelError> {
        let wide = self.wide_state.as_ref().ok_or_else(|| invalid("no wide state"))?;
        Ok(wide.done.is_done()?)
    }

    /// How many pairs of the wide step picked each expert of layer `i`, from the layer's
    /// record as the router's board has it (the ids follow the 16 bytes of the header).
    pub fn picked_counts(&self, i: usize, rows: u32, record: &[u8]) -> Vec<u32> {
        let shape = self.moe_at(i).shape;
        let picks = shape.top_k as usize * rows as usize;
        let mut counts = vec![0u32; shape.n_experts as usize];
        for id in record[16..16 + 4 * picks].as_chunks::<4>().0 {
            if let Some(count) = counts.get_mut(u32::from_le_bytes(*id) as usize) {
                *count += 1;
            }
        }
        counts
    }
}
