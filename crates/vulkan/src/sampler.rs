//! The sampler's kernels on a Vulkan device: the pick of each row from its logits.
//!
//! This is `ares_cuda`'s sampler for Vulkan: the same definitions of a pick (`ares-sampler`), the
//! same arithmetic operation for operation, the same records, steps and exchange between
//! devices, so that a request gets the same tokens on either backend and every record equals
//! the host's (`ares_sampler::sample_reference`) bit for bit. Logits stay on the device. Per row,
//! the shaders of `shaders/sample_*.comp` and `shaders/lp_*.comp` correct the logits (the
//! entries and the mask of the row), find the best few tokens (the greedy pick and the
//! candidates a grammar may fall back to), run the stages of the row's program that cut the set
//! of tokens or scale the temperature, draw the pick, and report the probabilities the row asks
//! for. Only an 80-byte record per row ([`SamplePick`](ares_sampler::SamplePick)) and, when
//! asked, a record of probabilities ([`LogprobOut`](ares_sampler::LogprobOut)) reach the host.
//!
//! What a pick is, the arithmetic and the reference that the kernels are compared with are in
//! the `ares-sampler` crate; its documentation defines every stage.
//!
//! # Exactness
//!
//! Everything that is summed over tokens is an integer, so the order in which invocations,
//! workgroups and devices add does not matter. Floating point goes through IEEE operations in
//! round-to-nearest that the compiler may not fuse (`precise` in the shaders), the division is
//! corrected by its exact remainder to the correctly rounded quotient (`div_rn` in
//! `shaders/common.glsl`, which says why not by a fused multiply-add), and the exponential and
//! the logarithm are polynomials of those operations, not the library's.
//!
//! The kernels that finish a stage work out the entropy, the deviation, a dynamic temperature
//! and mirostat in IEEE double precision, as the reference does: in the device's doubles, or, on
//! a device without `shaderFloat64`, in 64-bit integers that repeat their bits
//! (`shaders/soft_double.glsl`, held to the processor's doubles by `src/soft_double.rs`).
//!
//! # Against `ares_cuda`
//!
//! - The host types and constants are `ares-sampler`'s; the planning types here
//!   `SamplePlan`, `SampleStep`, `SampleBatch`, `Descent`, `PassMode` and `Phase` are the
//!   shared definitions now.
//! - The best score of a row, and the sums of a pass, are not raised in the row's state by 64-bit
//!   atomics (an optional feature on Vulkan): every chunk writes its result into the scratch
//!   area, and the kernel that reads it takes the maximum or the sum of the chunks. The row's
//!   state is 128 bytes (CUDA's is 256).
//! - The histograms of the radix descent are built in 32 KiB of shared memory, and a workgroup
//!   has 256 invocations: a device with less is refused at load. Reductions use subgroup
//!   operations of any width the device reports.
//! - Pipelines are made on first use or by [`SamplerKernels::prepare`].
//!
//! # Several devices
//!
//! In a tensor split each device holds the logits of a slice of the vocabulary. Every reduction
//! of the sampler is a maximum or an integer sum, so the devices run the same kernels on their
//! slices and exchange small partial results between the steps of a pick ([`SampleStep`]); the
//! exchange is the sum across devices the model has anyway (f32 values that add exactly: numbers
//! are split into limbs of 16 or 20 bits). All devices end with the same record.

use std::sync::Arc;

use ares_core::sampler::{PassMode, SAMPLE_MAX_VOCAB, SampleStep};
use ares_sampler::{ENTRIES_PER_ROW, LOGPROBS_MAX, SAMPLE_CANDIDATES, SampleBatch, SamplePlan};

use crate::device::Device;
use crate::error::{Error, Result};
use crate::memory::DevicePtr;
use crate::module::{Args, Lazy};
use crate::stream::Stream;
use crate::weights::image;

const THREADS: u32 = 256;
const BINS: u32 = 2048;
const BIN_WORDS: u32 = 4;
const CHUNK: u32 = 4096;
const MAX_CHUNKS: u32 = SAMPLE_MAX_VOCAB / CHUNK;
/// Entries per chunk in the list of a top kernel with the most candidates.
const LIST: u32 = LOGPROBS_MAX as u32 + 1;
/// f32 values per device and row in the exchange of the candidates: a logit and a token each, and
/// two words of status.
const fn top_values(candidates: usize) -> u32 {
    2 * candidates as u32 + 2
}
const PICK_VALUES: u32 = 2;
const PASS_VALUES: u32 = 24;
/// The tokens mirostat 1 estimates its exponent from.
const GATHER: u32 = ares_sampler::MIROSTAT_M as u32;
const GATHER_VALUES: u32 = 1 + 2 * GATHER;
const STATE_BYTES: u64 = 128;
/// The blocks that cover the entries of a row.
const ENTRY_BLOCKS: u32 = (ENTRIES_PER_ROW as u32).div_ceil(THREADS);

struct Set {
    device: Device,
    top: Arc<Lazy>,
    top_merge: Arc<Lazy>,
    top_join: Arc<Lazy>,
    raw_top: Arc<Lazy>,
    post_top: Arc<Lazy>,
    lp_merge: Arc<Lazy>,
    lp_join: Arc<Lazy>,
    scatter: Arc<Lazy>,
    mask: Arc<Lazy>,
    invert: Arc<Lazy>,
    scores: Arc<Lazy>,
    hist: Arc<Lazy>,
    export: Arc<Lazy>,
    decide: Arc<Lazy>,
    pass: Arc<Lazy>,
    pass_export: Arc<Lazy>,
    stage_decide: Arc<Lazy>,
    gather_export: Arc<Lazy>,
    miro1_decide: Arc<Lazy>,
    pick: Arc<Lazy>,
    pick_export: Arc<Lazy>,
    finish: Arc<Lazy>,
    pick_logit: Arc<Lazy>,
    report: Arc<Lazy>,
    draft_put: Arc<Lazy>,
    draft_rows: Arc<Lazy>,
}

impl Set {
    /// The kernels of the picks.
    fn picks(&self) -> [&Arc<Lazy>; 24] {
        [
            &self.top,
            &self.top_merge,
            &self.top_join,
            &self.raw_top,
            &self.post_top,
            &self.lp_merge,
            &self.lp_join,
            &self.scatter,
            &self.mask,
            &self.invert,
            &self.scores,
            &self.hist,
            &self.export,
            &self.decide,
            &self.pass,
            &self.pass_export,
            &self.stage_decide,
            &self.gather_export,
            &self.miro1_decide,
            &self.pick,
            &self.pick_export,
            &self.finish,
            &self.pick_logit,
            &self.report,
        ]
    }

    /// The kernels of the drafts.
    fn drafts(&self) -> [&Arc<Lazy>; 2] {
        [&self.draft_put, &self.draft_rows]
    }
}

/// The sampler's kernels on one device.
#[derive(Clone)]
pub struct SamplerKernels(Arc<Set>);

impl std::fmt::Debug for SamplerKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SamplerKernels(on {:?})", self.0.device)
    }
}

impl SamplerKernels {
    /// Prepares the kernels on `device`; a pipeline is made when its kernel is first launched, or
    /// by [`prepare`](Self::prepare).
    ///
    /// Refused on a device that cannot run them, with the reason: one with less than 32 KiB of
    /// shared memory for the histograms, or whose workgroups have fewer than 256 invocations. A
    /// device without `shaderFloat64` takes the kernels that keep its bits in 64-bit integers.
    pub fn load(device: &Device) -> Result<Self> {
        if let Some(reason) = &device.physical().sampler_unsupported {
            return Err(Error::Unsupported {
                device: device.info().name.clone(),
                reason: format!("the sampler cannot run: {reason}"),
            });
        }
        let lazy = |name: &str| -> Result<Arc<Lazy>> { Ok(Lazy::new(device, image(name)?)) };
        // The kernels with values in double precision, in the device's doubles or in integers.
        let doubles = device.physical().shader_float64;
        let exact = |name: &str| if doubles { lazy(name) } else { lazy(&format!("{name}_soft")) };
        Ok(Self(Arc::new(Set {
            device: device.clone(),
            top: lazy("sample_top")?,
            top_merge: lazy("sample_top_merge")?,
            top_join: lazy("sample_top_join")?,
            raw_top: lazy("lp_top_raw")?,
            post_top: lazy("lp_top_post")?,
            lp_merge: lazy("lp_top_merge")?,
            lp_join: lazy("lp_top_join")?,
            scatter: lazy("sample_scatter")?,
            mask: lazy("sample_mask")?,
            invert: lazy("sample_invert")?,
            scores: lazy("sample_scores")?,
            hist: lazy("sample_hist")?,
            export: lazy("sample_export")?,
            decide: lazy("sample_decide")?,
            pass: lazy("sample_pass")?,
            pass_export: lazy("sample_pass_export")?,
            stage_decide: exact("sample_stage_decide")?,
            gather_export: lazy("sample_gather_export")?,
            miro1_decide: exact("sample_miro1_decide")?,
            pick: lazy("sample_pick")?,
            pick_export: lazy("sample_pick_export")?,
            finish: lazy("sample_finish")?,
            pick_logit: lazy("lp_pick_logit")?,
            report: exact("lp_finish")?,
            draft_put: lazy("draft_put")?,
            draft_rows: lazy("draft_rows")?,
        })))
    }

    pub fn device(&self) -> &Device {
        &self.0.device
    }

    /// Makes the pipelines of every kernel now, on all cores: the runtime calls this when it
    /// loads a model, so that no step pays for a compilation. The kernels of the drafts read the
    /// layer kernels' step record and are made only on a device that runs the layer kernels.
    pub fn prepare(&self) -> Result<()> {
        let set = &*self.0;
        let mut all: Vec<&Arc<Lazy>> = set.picks().to_vec();
        if set.device.physical().quantized_unsupported.is_none() {
            all.extend(set.drafts());
        }
        crate::module::make_all(&self.0.device, &all)
    }

    /// The scratch memory of a batch of up to `rows` rows: the rows' state, the lists of the
    /// chunks and the histograms.
    pub fn scratch_bytes(rows: u32) -> u64 {
        u64::from(rows) * (STATE_BYTES + Self::lists_bytes() + Self::hist_bytes())
    }

    fn lists_bytes() -> u64 {
        u64::from(MAX_CHUNKS * LIST) * 8
    }

    fn hist_bytes() -> u64 {
        u64::from(BINS * BIN_WORDS) * 4
    }

    /// The f32 values of the exchange buffer for up to `rows` rows on `devices` devices.
    pub fn exchange_values(rows: u32, devices: u32) -> u32 {
        let per_device = top_values(LOGPROBS_MAX).max(PASS_VALUES).max(GATHER_VALUES);
        rows * (BINS * BIN_WORDS).max(devices * per_device)
    }

    /// Enqueues clearing a scratch area for `rows` rows. Once, before its first use: the kernels
    /// leave it as they need it.
    ///
    /// # Safety
    ///
    /// `scratch` must address [`SamplerKernels::scratch_bytes`]`(rows)` bytes of live memory on
    /// the stream's device.
    pub unsafe fn clear(&self, stream: &Stream, scratch: DevicePtr, rows: u32) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe { stream.fill(scratch, 0, Self::scratch_bytes(rows) as usize) }
    }

    /// Enqueues the table of the columns of a device that holds a token list: `inverse[token]` is
    /// the column of the token, or `u32::MAX`. Once, when the device part is built.
    ///
    /// # Safety
    ///
    /// `tokens` must address `n_local` u32 and `inverse` `vocab` u32 of live memory on the
    /// stream's device, every token below `vocab`.
    pub unsafe fn invert(
        &self,
        stream: &Stream,
        tokens: DevicePtr,
        n_local: u32,
        inverse: DevicePtr,
        vocab: u32,
    ) -> Result<()> {
        let blocks = n_local.div_ceil(THREADS);
        // SAFETY: the arguments match sample_invert.comp; the memory is the caller's guarantee.
        unsafe {
            stream.fill(inverse, 0xff, vocab as usize * 4)?;
            self.0.invert.get()?.launch(
                stream,
                [blocks, 1, 1],
                Args::new().ptr(tokens).ptr(inverse).u32(n_local).u32(vocab),
            )
        }
    }

    /// Enqueues reading the logits of chosen tokens at the wanted rows of `batch`, before the
    /// picks change them: `pairs` holds `n` pairs of u32 (the wanted row, the token), and
    /// `out[k]` becomes the logit of pair `k`, or NaN when the token is not among this
    /// device's columns.
    ///
    /// # Safety
    ///
    /// `batch.logits` must hold `batch.n_rows` rows of `batch.stride` values (and
    /// `batch.inverse`, when it is not null, `batch.vocab` u32), `pairs` `2 * n` u32 with every
    /// row below `batch.n_rows`, and `out` `n` f32, all live memory of the stream's device.
    pub unsafe fn scores(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        pairs: DevicePtr,
        n: u32,
        out: DevicePtr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let first = if batch.inverse == DevicePtr::NULL { batch.first } else { 0 };
        let args = Args::new()
            .ptr(batch.logits)
            .ptr(batch.inverse)
            .ptr(pairs)
            .ptr(out)
            .u32(batch.stride)
            .u32(first)
            .u32(batch.n_local)
            .u32(batch.vocab)
            .u32(n);
        // SAFETY: the arguments match sample_scores.comp; the memory is the caller's guarantee.
        unsafe { self.0.scores.get()?.launch(stream, [n.div_ceil(THREADS), 1, 1], args) }
    }

    /// Enqueues one part of the picks of `batch` and returns the number of f32 values at
    /// `batch.exchange` that all devices must add up before the next part (0: nothing to
    /// exchange). Every device runs the same parts in the same order.
    ///
    /// # Safety
    ///
    /// The pointers of `batch` must address live memory of the stream's device with the sizes its
    /// fields document, and the scratch area must hold `batch.n_rows` rows.
    pub unsafe fn enqueue(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        step: SampleStep,
    ) -> Result<u32> {
        if batch.n_rows == 0 {
            return Ok(0);
        }
        let invalid = |detail: String| Err(Error::invalid("sampler", detail));
        if batch.n_local == 0 || batch.n_local > SAMPLE_MAX_VOCAB {
            return invalid(format!(
                "{} logits per row; a device holds 1 to {SAMPLE_MAX_VOCAB}",
                batch.n_local
            ));
        }
        if batch.rank >= batch.devices || batch.devices > 16 {
            return invalid(format!("device {} of {}", batch.rank, batch.devices));
        }
        if batch.n_rows > batch.capacity {
            return invalid(format!(
                "{} rows in a scratch area for {}",
                batch.n_rows, batch.capacity
            ));
        }
        let max_rows = self.0.device.physical().max_work_group_count[1];
        if batch.n_rows > max_rows {
            return invalid(format!("{} rows; the device launches {max_rows}", batch.n_rows));
        }
        let rows = batch.n_rows;
        let devices = batch.devices;
        let chunks = batch.n_local.div_ceil(CHUNK);
        let state = batch.scratch;
        // The histograms rely on being left clear by the batch before, so the arrays lie where
        // the capacity puts them, whatever this batch's size.
        let capacity = u64::from(batch.capacity);
        let lists = state.offset(capacity * STATE_BYTES);
        let hist = lists.offset(capacity * Self::lists_bytes());
        let lists_words = (Self::lists_bytes() / 4) as u32;
        let several = devices > 1;
        let chunk_grid = [chunks, rows, 1];
        let row_grid = [rows, 1, 1];
        // The sum across devices has to cover this many values.
        let sum = |per_row: u32| if several { rows * per_row } else { 0 };
        let s = &*self.0;
        // SAFETY: the arguments of every launch below match its shader's push constants in
        // shaders/sample_*.comp and lp_*.comp, and the caller guarantees the memory behind the
        // pointers.
        unsafe {
            match step {
                SampleStep::RawTop | SampleStep::PostTop => {
                    let raw = step == SampleStep::RawTop;
                    let top = if raw { &s.raw_top } else { &s.post_top };
                    top.get()?.launch(stream, chunk_grid, self.top_args(batch, lists))?;
                    s.lp_merge.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(lists)
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.logprobs)
                            .u32(chunks)
                            .u32(devices)
                            .u32(batch.rank)
                            .u32(u32::from(raw)),
                    )?;
                    Ok(sum(devices * top_values(LOGPROBS_MAX)))
                }
                SampleStep::RawJoin | SampleStep::PostJoin => {
                    s.lp_join.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.logprobs)
                            .u32(devices)
                            .u32(u32::from(step == SampleStep::RawJoin)),
                    )?;
                    Ok(0)
                }
                SampleStep::Correct => {
                    if batch.entries != DevicePtr::NULL {
                        s.scatter.get()?.launch(
                            stream,
                            [ENTRY_BLOCKS, rows, 1],
                            Args::new()
                                .ptr(batch.logits)
                                .ptr(batch.inverse)
                                .ptr(batch.params)
                                .ptr(batch.entries)
                                .u32(batch.stride)
                                .u32(batch.n_local)
                                .u32(batch.first)
                                .u32(batch.vocab),
                        )?;
                    }
                    if batch.masks != DevicePtr::NULL {
                        s.mask.get()?.launch(
                            stream,
                            chunk_grid,
                            Args::new()
                                .ptr(batch.logits)
                                .ptr(batch.tokens)
                                .ptr(batch.params)
                                .ptr(batch.masks)
                                .u32(batch.stride)
                                .u32(batch.n_local)
                                .u32(batch.first)
                                .u32(CHUNK)
                                .u32(batch.mask_words),
                        )?;
                    }
                    Ok(0)
                }
                SampleStep::Top => {
                    s.top.get()?.launch(stream, chunk_grid, self.top_args(batch, lists))?;
                    s.top_merge.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(lists)
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.out)
                            .u32(chunks)
                            .u32(devices)
                            .u32(batch.rank),
                    )?;
                    Ok(sum(devices * top_values(SAMPLE_CANDIDATES)))
                }
                SampleStep::Join => {
                    s.top_join.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.out)
                            .u32(devices),
                    )?;
                    Ok(0)
                }
                SampleStep::Level(descent, position, level) => {
                    s.hist.get()?.launch(
                        stream,
                        chunk_grid,
                        Args::new()
                            .ptr(batch.logits)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(hist)
                            .u32(batch.stride)
                            .u32(batch.n_local)
                            .u32(CHUNK)
                            .u32(descent as u32)
                            .u32(level)
                            .u32(position),
                    )?;
                    let bins = if level == 1 { BINS } else { BINS / 2 };
                    s.export.get()?.launch(
                        stream,
                        [bins / THREADS, rows, 1],
                        Args::new()
                            .ptr(hist)
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .u32(descent as u32)
                            .u32(position),
                    )?;
                    Ok(sum(BINS * BIN_WORDS))
                }
                SampleStep::Decide(descent, position, level) => {
                    s.decide.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .u32(descent as u32)
                            .u32(level)
                            .u32(position),
                    )?;
                    Ok(0)
                }
                SampleStep::Pass(mode, position) => {
                    self.pass_launch(stream, batch, lists, lists_words, mode, position)?;
                    s.pass_export.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(lists)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.exchange)
                            .u32(chunks)
                            .u32(devices)
                            .u32(batch.rank)
                            .u32(mode as u32)
                            .u32(position),
                    )?;
                    Ok(sum(devices * PASS_VALUES))
                }
                SampleStep::Stage(phase, position) => {
                    s.stage_decide.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .u32(devices)
                            .u32(phase as u32)
                            .u32(position),
                    )?;
                    Ok(0)
                }
                SampleStep::Gather(position) => {
                    self.pass_launch(
                        stream,
                        batch,
                        lists,
                        lists_words,
                        PassMode::Gather,
                        position,
                    )?;
                    s.gather_export.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(state)
                            .ptr(batch.params)
                            .ptr(lists)
                            .ptr(batch.exchange)
                            .u32(lists_words)
                            .u32(devices)
                            .u32(batch.rank)
                            .u32(position),
                    )?;
                    Ok(sum(devices * GATHER_VALUES))
                }
                SampleStep::Mirostat1(position) => {
                    s.miro1_decide.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .u32(devices)
                            .u32(position),
                    )?;
                    Ok(0)
                }
                SampleStep::Pick => {
                    s.pick.get()?.launch(
                        stream,
                        chunk_grid,
                        Args::new()
                            .ptr(batch.logits)
                            .ptr(batch.tokens)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(lists)
                            .u32(batch.stride)
                            .u32(batch.n_local)
                            .u32(batch.first)
                            .u32(CHUNK),
                    )?;
                    if !several {
                        return Ok(0);
                    }
                    s.pick_export.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(lists)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.exchange)
                            .u32(chunks)
                            .u32(devices)
                            .u32(batch.rank),
                    )?;
                    Ok(rows * devices * PICK_VALUES)
                }
                SampleStep::Finish => {
                    s.finish.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(lists)
                            .ptr(state)
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(batch.out)
                            .u32(chunks)
                            .u32(devices),
                    )?;
                    Ok(0)
                }
                SampleStep::PickLogit => {
                    s.pick_logit.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.logits)
                            .ptr(batch.inverse)
                            .ptr(batch.params)
                            .ptr(batch.entries)
                            .ptr(batch.out)
                            .ptr(batch.exchange)
                            .u32(batch.stride)
                            .u32(batch.n_local)
                            .u32(batch.first)
                            .u32(batch.vocab)
                            .u32(devices)
                            .u32(batch.rank),
                    )?;
                    Ok(sum(devices * PASS_VALUES))
                }
                SampleStep::Report => {
                    s.report.get()?.launch(
                        stream,
                        row_grid,
                        Args::new()
                            .ptr(batch.exchange)
                            .ptr(batch.params)
                            .ptr(state)
                            .ptr(batch.out)
                            .ptr(batch.logprobs)
                            .u32(devices),
                    )?;
                    Ok(0)
                }
            }
        }
    }

    /// The arguments of the top shaders (`sample_top.glsl`).
    fn top_args(&self, batch: &SampleBatch, lists: DevicePtr) -> Args {
        Args::new()
            .ptr(batch.logits)
            .ptr(batch.tokens)
            .ptr(lists)
            .ptr(batch.params)
            .ptr(batch.scratch)
            .u32(batch.stride)
            .u32(batch.n_local)
            .u32(batch.first)
            .u32(CHUNK)
    }

    /// The pass over the chunks of a row (`sample_pass.comp`).
    ///
    /// # Safety
    ///
    /// As [`SamplerKernels::enqueue`].
    unsafe fn pass_launch(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        lists: DevicePtr,
        lists_words: u32,
        mode: PassMode,
        position: u32,
    ) -> Result<()> {
        // SAFETY: the arguments match sample_pass.comp; the memory is the caller's guarantee.
        unsafe {
            self.0.pass.get()?.launch(
                stream,
                [batch.n_local.div_ceil(CHUNK), batch.n_rows, 1],
                Args::new()
                    .ptr(batch.logits)
                    .ptr(batch.params)
                    .ptr(batch.scratch)
                    .ptr(lists)
                    .u32(batch.stride)
                    .u32(batch.n_local)
                    .u32(CHUNK)
                    .u32(lists_words)
                    .u32(mode as u32)
                    .u32(position),
            )
        }
    }

    /// Enqueues all parts of the picks of `batch` for rows that need `plan`. `exchange(ptr, n)`
    /// is called between parts when there are several devices, to enqueue the sum of `n` f32
    /// values at `ptr` over all of them.
    ///
    /// # Safety
    ///
    /// As [`SamplerKernels::enqueue`].
    pub unsafe fn sample<E: From<Error>>(
        &self,
        stream: &Stream,
        batch: &SampleBatch,
        plan: SamplePlan,
        mut exchange: impl FnMut(DevicePtr, u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        for step in plan.steps(batch.devices) {
            // SAFETY: the caller's guarantee.
            let values = unsafe { self.enqueue(stream, batch, step)? };
            if values > 0 {
                exchange(batch.exchange, values)?;
            }
        }
        Ok(())
    }
}

/// What drafts that stay on the device need besides the block that computes them
/// (`shaders/draft_*.comp`).
impl SamplerKernels {
    /// The tokens of `n` picks at `picks` (`ares_sampler::SamplePick` records) go where the next
    /// kernels read them: pick `c` to `next_tokens[c]` for `c < n_next` (the token array of the
    /// next link's step record), to `record_tokens[record_rows[c]]` (the token of the row that
    /// verifies it) and to `drafts[draft_at[c]]` (what the host reads).
    ///
    /// # Safety
    ///
    /// The pointers must address live memory of the stream's device: `n` picks, `n` indices in
    /// `record_rows` and `draft_at`, and u32 arrays that hold every index named.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draft_put(
        &self,
        stream: &Stream,
        picks: DevicePtr,
        n: u32,
        next_tokens: DevicePtr,
        n_next: u32,
        record_tokens: DevicePtr,
        record_rows: DevicePtr,
        drafts: DevicePtr,
        draft_at: DevicePtr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(picks)
            .ptr(next_tokens)
            .ptr(record_tokens)
            .ptr(record_rows)
            .ptr(drafts)
            .ptr(draft_at)
            .u32(n)
            .u32(n_next);
        // SAFETY: the arguments match draft_put.comp; the memory is the caller's guarantee.
        unsafe { self.0.draft_put.get()?.launch(stream, [1, 1, 1], args) }
    }

    /// `dst[r] = src[index[r]]` for `n` rows of `d` f32 values; `index` has `n` u32.
    ///
    /// # Safety
    ///
    /// The pointers must address live memory of the stream's device of those sizes, and `src`
    /// every row `index` names.
    pub unsafe fn gather_hidden(
        &self,
        stream: &Stream,
        dst: DevicePtr,
        src: DevicePtr,
        index: DevicePtr,
        n: u32,
        d: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(dst).ptr(src).ptr(index).u32(d);
        // SAFETY: the arguments match draft_rows.comp; the memory is the caller's guarantee.
        unsafe { self.0.draft_rows.get()?.launch(stream, [n, 1, 1], args) }
    }
}
