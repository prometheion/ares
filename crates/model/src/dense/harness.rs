//! The smallest driver of a device part: one device, one thread, every step
//! waited for. Tests and measurements use it to run steps, single blocks and
//! commits without the runtime, and to put state on the device and read it
//! back. The runtime drives the same [`Part`] through [`super::Dense`].

use ares_core::Ledger;
use ares_cuda::{Segment, StepRecord};
use ares_gpu::{Cuda, DevicePtr, ENTRY_CELLS, Gpu, GpuDevice, StateFormat, StepDims};
use ares_gpu::{Device as _, DeviceBuffer as _, Event as _, Kernels as _, Stream as _};
use ares_runtime::{ModelError, PinnedRam};

use super::part::{Options, PAGE_ENTRY, Part, PartSetup, StepEnv};
use super::placement::Placement;
use crate::dense::DenseArchitecture;
use crate::dense::Shape;
use crate::dense::Tensors;

/// A model on one device, driven step by step.
#[derive(Debug)]
pub struct Harness<B: Gpu, A: DenseArchitecture> {
    device: B::Device,
    stream: B::Stream,
    part: Part<B, A>,
    record: B::DeviceBuffer,
    tables: B::DeviceBuffer,
    pages: B::DeviceBuffer,
    ledger: Ledger,
    d: usize,
    state: StateFormat,
    /// The record of the last step and its segments, for its commit.
    last: Option<StepRecord>,
    last_segments: Vec<Segment>,
    /// The event behind a step, and the share of it done the part's wait said
    /// (`part/progress.rs`).
    end: B::Event,
    share: std::sync::atomic::AtomicU32,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl<B: Gpu, A: DenseArchitecture> Harness<B, A> {
    /// Opens the whole model on `device` for `slots` sequences of up to
    /// `cells` positions each. Every sequence owns its pages from the start.
    pub fn open<D: GpuDevice<Gpu = B>>(
        device: &D,
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        slots: u32,
        cells: u32,
    ) -> Result<Self, ModelError> {
        Self::open_placed(device, c, w, &Placement::single(c), opts, slots, cells)
    }

    /// [`Harness::open`] for a placement on one device: [`Placement::single`],
    /// possibly with the MTP block ([`Placement::with_mtp`]).
    pub fn open_placed<D: GpuDevice<Gpu = B>>(
        device: &D,
        c: &Shape,
        w: &Tensors<'_>,
        placement: &Placement,
        opts: &Options,
        slots: u32,
        cells: u32,
    ) -> Result<Self, ModelError> {
        Self::open_placed_with(device, c, w, placement, opts, slots, cells, 0, 0)
    }

    /// [`Harness::open`] with room for checkpoints (`open_placed_with`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_checkpoints<D: GpuDevice<Gpu = B>>(
        device: &D,
        c: &Shape,
        w: &Tensors<'_>,
        opts: &Options,
        slots: u32,
        cells: u32,
        checkpoints: u32,
        ram_bytes: u64,
    ) -> Result<Self, ModelError> {
        Self::open_placed_with(
            device,
            c,
            w,
            &Placement::single(c),
            opts,
            slots,
            cells,
            checkpoints,
            ram_bytes,
        )
    }

    /// [`Harness::open_placed`] with `checkpoints` places of page-locked RAM (`ram_bytes`
    /// the RAM limit) for `save_state` and `restore_state`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_placed_with<D: GpuDevice<Gpu = B>>(
        device: &D,
        c: &Shape,
        w: &Tensors<'_>,
        placement: &Placement,
        opts: &Options,
        slots: u32,
        cells: u32,
        checkpoints: u32,
        ram_bytes: u64,
    ) -> Result<Self, ModelError> {
        if placement.n_devices() != 1 {
            return Err(ModelError::Invalid("a harness drives one device".into()));
        }
        if opts.near_pages.is_some() {
            return Err(ModelError::Invalid(
                "a harness keeps every page's K and V in VRAM: no near pages".into(),
            ));
        }
        let device = ares_gpu::device_of(device);
        let kernels = B::Kernels::load(device)?;
        let stream = B::Stream::new(device)?;
        let table_stride = cells.div_ceil(ENTRY_CELLS).max(1);
        let pages = slots * table_stride;
        let mut ledger =
            Ledger::new(format!("{}{}", B::NAME, device.ordinal()), device.mem_info()?.0);
        let page_bytes = super::part::page_bytes(c, placement, 0, opts);
        let pool_bytes = (u64::from(pages) * page_bytes).max(64);
        let record_bytes =
            (128 + 32 * u64::from(slots) + 24 * u64::from(opts.max_rows)).next_multiple_of(64);
        ledger.reserve("state pages", pool_bytes)?;
        ledger.reserve("page tables", u64::from(pages) * 4)?;
        ledger.reserve("step record", record_bytes)?;
        // A harness has no conductor; checkpoints are only there when a test asks for them.
        let ram = PinnedRam::new(ram_bytes);
        let part = Part::open(
            c,
            w,
            placement,
            opts,
            PartSetup {
                index: 0,
                device,
                kernels: &kernels,
                ledger: &mut ledger,
                max_slots: slots,
                pages,
                table_stride,
                checkpoints,
                ram: &ram,
                table: None,
            },
        )?;
        let mut harness = Self {
            device: device.clone(),
            part,
            record: B::DeviceBuffer::new(device, record_bytes)?,
            tables: B::DeviceBuffer::new(device, (u64::from(pages) * 4).max(16))?,
            pages: B::DeviceBuffer::new(device, pool_bytes)?,
            ledger,
            d: c.n_embd,
            state: opts.state,
            last: None,
            last_segments: Vec::new(),
            end: B::Event::new(device)?,
            share: std::sync::atomic::AtomicU32::new(0),
            stream,
        };
        // Slot `s` owns the pages `s * table_stride ..`, in order.
        let entries: Vec<u32> = (0..pages).map(|p| p | PAGE_ENTRY).collect();
        let table_bytes: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
        harness.tables.write(0, &table_bytes)?;
        for slot in 0..slots {
            let own =
                &entries[(slot * table_stride) as usize..((slot + 1) * table_stride) as usize];
            harness.part.update_table(slot, 0, own.iter().copied())?;
        }
        Ok(harness)
    }

    /// The part.
    pub fn part(&self) -> &Part<B, A> {
        &self.part
    }

    /// Whether steps of few rows run their blocks as CUDA graphs ([`Part::set_graphs`]).
    pub fn set_graphs(&mut self, on: bool) {
        self.part.set_graphs(on);
    }

    /// The device's memory accounts: who reserved what.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    fn upload(&mut self, record: &StepRecord) -> Result<StepDims, ModelError> {
        let bytes = record.as_bytes();
        if bytes.len() as u64 > self.record.len() {
            return Err(ModelError::Invalid(format!(
                "a step record of {} bytes; the harness holds {}",
                bytes.len(),
                self.record.len()
            )));
        }
        self.record.write(0, bytes)?;
        Ok(record.dims())
    }

    /// Runs one step and waits for it. Returns the logits of `out_rows`, a
    /// row of the vocabulary each.
    pub fn step(
        &mut self,
        segments: &[Segment],
        tokens: &[u32],
        out_rows: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.step_with(segments, tokens, None, &[], out_rows)
    }

    /// [`Harness::step`] with rows that take other values than their tokens'
    /// embedding (`rows`: the step's row and its `d` values, an image's rows,
    /// copied over the gathered ones as the runtime's image stage is) and the
    /// rows' rotary positions (`None`: their cells).
    pub fn step_with(
        &mut self,
        segments: &[Segment],
        tokens: &[u32],
        rotary: Option<&[[i32; 4]]>,
        rows: &[(u32, Vec<f32>)],
        out_rows: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.step_inner(segments, tokens, rotary, rows, out_rows, &[])
    }

    /// [`Harness::step`] with rows whose positions in the step are those of a replay
    /// (`replay` ranges, counted from the step's first row): they read the cached cells and
    /// write nothing to the shared pages, while the sliding rings still write them.
    pub fn step_replay(
        &mut self,
        segments: &[Segment],
        tokens: &[u32],
        out_rows: &[u32],
        replay: &[std::ops::Range<u32>],
    ) -> Result<Vec<f32>, ModelError> {
        self.step_inner(segments, tokens, None, &[], out_rows, replay)
    }

    fn step_inner(
        &mut self,
        segments: &[Segment],
        tokens: &[u32],
        rotary: Option<&[[i32; 4]]>,
        rows: &[(u32, Vec<f32>)],
        out_rows: &[u32],
        replay: &[std::ops::Range<u32>],
    ) -> Result<Vec<f32>, ModelError> {
        let record = StepRecord::new(segments, tokens, rotary, out_rows)?;
        let staged = if rows.is_empty() {
            None
        } else {
            let values: Vec<f32> = rows.iter().flat_map(|(_, v)| v.iter().copied()).collect();
            let buffer = B::DeviceBuffer::new(&self.device, values.len() as u64 * 4)?;
            buffer.write(0, &bytes_of(&values))?;
            let bytes = self.d as u64 * 4;
            let splices = rows
                .iter()
                .enumerate()
                .map(|(i, (row, _))| crate::blocks::rows::Splice {
                    row: *row,
                    rows: 1,
                    from: crate::blocks::rows::SpliceFrom::Device(
                        buffer.ptr().offset(i as u64 * bytes),
                    ),
                })
                .collect();
            self.part.splice_rows(splices);
            Some(buffer)
        };
        self.part.set_rotary(rotary.map_or_else(Vec::new, <[[i32; 4]]>::to_vec));
        let dims = self.upload(&record)?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens,
            segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay,
        };
        let logits = self.part.enqueue(&env)?;
        // The wait goes through the step's marks, as the runtime's worker does.
        self.share.store(0, std::sync::atomic::Ordering::Relaxed);
        self.end.record(&self.stream)?;
        self.part.wait_sharing(&self.end, &self.share)?;
        drop(staged);
        self.last = Some(record);
        self.last_segments = segments.to_vec();
        let Some(logits) = logits else { return Ok(Vec::new()) };
        let mut bytes = vec![0u8; out_rows.len() * logits.stride as usize * 4];
        self.part.scratch().read(self.part.logits_offset(), &mut bytes)?;
        Ok(floats(&bytes))
    }

    /// For tests of the MTP block alone: a step of the model of `tokens` from cell `pos0` of
    /// slot 0 whose last hidden states are `hidden` (a row of the residual, every stream, per
    /// token), which the block follows (`Part::enqueue_mtp_step`, `Part::mtp_follow`).
    pub fn mtp_follow_hidden(
        &mut self,
        pos0: u32,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<(), ModelError> {
        let n = tokens.len() as u32;
        let segments = [Segment { row0: 0, n_rows: n, slot: 0, pos0: pos0 as i32, direct: true }];
        let record = StepRecord::new(&segments, tokens, None, &[])?;
        let dims = self.upload(&record)?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens,
            segments: &segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        self.part.enqueue_mtp_step(&env, hidden)?;
        self.part.mtp_follow(&self.stream, self.tables.ptr(), self.pages.ptr())?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// A chain of `links` greedy drafts of the MTP block for slot 0, whose newest token is
    /// `token` at cell `pos0`, in a step that only drafts (`Part::enqueue_chains`): the block
    /// first follows the rows of the last step. Returns the drafts.
    pub fn mtp_chain(
        &mut self,
        pos0: u32,
        token: u32,
        links: usize,
    ) -> Result<Vec<u32>, ModelError> {
        let n = links as u32 + 1;
        let segments = [Segment { row0: 0, n_rows: n, slot: 0, pos0: pos0 as i32, direct: false }];
        let mut tokens = vec![0u32; n as usize];
        tokens[0] = token;
        let record = StepRecord::new(&segments, &tokens, None, &[])?;
        let tokens_at = u64::from(record.tokens_offset());
        let dims = self.upload(&record)?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens: &tokens,
            segments: &segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        let rows = vec![ares_sampler::SampleParams::GREEDY.row(0); links];
        self.part.mtp_step(super::part::MtpStep {
            tokens: self.record.ptr().offset(tokens_at),
            chains: vec![super::part::MtpChain {
                segment: 0,
                token,
                rows,
                needs: Vec::new(),
                place: 0,
            }],
            chances: None,
        })?;
        self.part.enqueue_chains(&env)?;
        self.stream.synchronize()?;
        let drafted = self
            .part
            .drafted()
            .ok_or_else(|| ModelError::Invalid("the step drafted nothing".into()))?;
        let (scratch, _) =
            self.part.mtp_scratch(0).ok_or_else(|| ModelError::Invalid("no MTP block".into()))?;
        let mut bytes = vec![0u8; drafted.tokens as usize * 4];
        scratch.read(drafted.ptr.as_raw() - scratch.ptr().as_raw(), &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    }

    /// For tests of a draft block of the model's kind alone ([`Part::mtp_block_probe`]): one
    /// row at cell `cell` of slot 0 from the residual row `hidden` and the embedding row
    /// `embedding`. Returns the block's input, its residual after the layer and its final mix.
    pub fn mtp_block_probe(
        &mut self,
        cell: u32,
        hidden: &[f32],
        embedding: &[f32],
    ) -> Result<[Vec<f32>; 3], ModelError> {
        let segments = [Segment { row0: 0, n_rows: 1, slot: 0, pos0: cell as i32, direct: true }];
        let tokens = [0u32];
        let record = StepRecord::new(&segments, &tokens, None, &[])?;
        let dims = self.upload(&record)?;
        let h = B::DeviceBuffer::new(&self.device, hidden.len() as u64 * 4)?;
        h.write(0, &bytes_of(hidden))?;
        let e = B::DeviceBuffer::new(&self.device, embedding.len() as u64 * 4)?;
        e.write(0, &bytes_of(embedding))?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens: &tokens,
            segments: &segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        // SAFETY: both buffers hold their rows on the part's device and live past the probe,
        // which waits for the stream.
        unsafe { self.part.mtp_block_probe(&env, h.ptr(), e.ptr()) }
    }

    /// For tests of the MTP block alone: the residual a link of the last chain left (every
    /// stream of its row) and the draft head's logits of the chain's last link.
    pub fn mtp_link(&self, link: u32) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let (scratch, [out, logits, _]) =
            self.part.mtp_scratch(link).ok_or_else(|| ModelError::Invalid("no link".into()))?;
        let mut residual = vec![0u8; self.part.residual_width() as usize * 4];
        scratch.read(out, &mut residual)?;
        let mut head = vec![0u8; self.part.draft_head_rows() as usize * 4];
        scratch.read(logits, &mut head)?;
        Ok((floats(&residual), floats(&head)))
    }

    /// A pass of the DFlash drafter for slot 0, whose newest token is `token` at cell `pos0`,
    /// behind the steps whose rows it has: a whole block. Returns the drafts; what the
    /// selector chose them from is in [`Drafter::lattice`](crate::dflash::Drafter::lattice).
    pub fn dflash_draft(&mut self, pos0: u32, token: u32) -> Result<Vec<u32>, ModelError> {
        let none = || ModelError::Invalid("no DFlash drafter".into());
        let wanted = self.part.dflash().ok_or_else(none)?.config().drafts() as u32;
        let seq = crate::dflash::PassSeq {
            slot: 0,
            position: pos0,
            newest: token,
            record_row: u32::MAX,
            wanted,
            place: 0,
        };
        let list = B::DeviceBuffer::new(&self.device, u64::from(wanted) * 4)?;
        self.part.dflash_pass(&self.stream, DevicePtr::NULL, &[seq], list.ptr())?;
        self.stream.synchronize()?;
        let mut bytes = vec![0u8; wanted as usize * 4];
        list.read(0, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    }

    /// How far the last step said it had got as the harness waited for it (the share of it
    /// done in millionths plus one, 0 for nothing said), and the marks it went through.
    pub fn progress(&self) -> (u32, usize) {
        (self.share.load(std::sync::atomic::Ordering::Relaxed), self.part.progress_marks())
    }

    /// Saves the state of `slot` (including its sliding-window rings) into checkpoint
    /// `place`.
    pub fn save_state(&mut self, slot: u32, place: u32) -> Result<(), ModelError> {
        self.part.save_state(&self.stream, slot, place)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Saves checkpoints at positions inside the rows of the last step
    /// ([`Part::save_inside`]).
    pub fn save_inside(&mut self, saves: &[ares_runtime::InnerSave]) -> Result<(), ModelError> {
        self.part.hold_places(saves)?;
        self.part.save_inside(&self.stream, saves)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Restores checkpoint `place` into `slot`.
    pub fn restore_state(&mut self, slot: u32, place: u32) -> Result<(), ModelError> {
        self.part.restore_state(&self.stream, slot, place)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// The bytes of `slot`'s state on the device: recurrent state and sliding-window rings.
    pub fn read_state(&self, slot: u32) -> Result<Vec<u8>, ModelError> {
        self.stream.synchronize()?;
        self.part.read_slot_state(slot)
    }

    /// Commits the draft windows of the last step: `accepted[i]` rows of its
    /// segment `i` (segments that were direct are skipped by the kernels). The
    /// part learns the outcome of each window first, as the runtime's commit
    /// tells it ([`Part::commit_windows`]): the MTP block follows the accepted
    /// rows of the window at the start of the next step.
    pub fn commit(&mut self, accepted: &[u32]) -> Result<(), ModelError> {
        let mut record =
            self.last.take().ok_or_else(|| ModelError::Invalid("no step to commit".into()))?;
        let windows = std::mem::take(&mut self.last_segments);
        self.part.commit_windows(
            windows
                .iter()
                .zip(accepted)
                .filter(|(s, _)| !s.direct)
                .map(|(s, rows)| (s.slot, s.pos0 as u32, *rows)),
        );
        for (segment, rows) in accepted.iter().enumerate() {
            record.set_accepted(segment, *rows)?;
        }
        let dims = self.upload(&record)?;
        self.part.enqueue_commit(&self.stream, self.record.ptr(), dims, false, self.pages.ptr())?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Runs block `i` of the part alone on the rows `x` (`d` values each) of
    /// the given segments and returns the block's output rows. The block
    /// reads and advances the state on the device as in a step.
    pub fn block(
        &mut self,
        i: usize,
        segments: &[Segment],
        x: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        let n = x.len() / self.d;
        let tokens = vec![0; n];
        let record = StepRecord::new(segments, &tokens, None, &[])?;
        let dims = self.upload(&record)?;
        self.part.scratch().write(self.part.x_offset(), &bytes_of(x))?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens: &tokens,
            segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        self.part.enqueue_begin(&env)?;
        // The rotary table of the step, which `enqueue` builds with the input.
        self.part.enqueue_rope(&env)?;
        self.part.enqueue_block(&env, i)?;
        self.part.enqueue_finish(&env)?;
        self.stream.synchronize()?;
        self.last = Some(record);
        let mut bytes = vec![0u8; x.len() * 4];
        self.part.scratch().read(self.part.x_offset(), &mut bytes)?;
        Ok(floats(&bytes))
    }

    /// Runs every block of the part in turn on the rows of `segments`, as one
    /// step, and returns the residual stream after each block. `input(i)`
    /// gives the rows block `i` reads (`d` values each), or `None` for what
    /// the block before it left; block 0 must be given its rows. The blocks
    /// read and advance the state on the device as in a step, and a draft
    /// window is committed with [`Harness::commit`] as after a step.
    pub fn blocks(
        &mut self,
        segments: &[Segment],
        mut input: impl FnMut(usize) -> Option<Vec<f32>>,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let n: usize = segments.iter().map(|s| s.n_rows as usize).sum();
        let tokens = vec![0; n];
        let record = StepRecord::new(segments, &tokens, None, &[])?;
        let dims = self.upload(&record)?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens: &tokens,
            segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        self.part.enqueue_begin(&env)?;
        self.part.enqueue_rope(&env)?;
        let mut after = Vec::with_capacity(self.part.n_blocks());
        for i in 0..self.part.n_blocks() {
            match input(i) {
                Some(x) if x.len() == n * self.d => {
                    // The write does not go through the stream: the block
                    // before must have ended.
                    self.stream.synchronize()?;
                    self.part.scratch().write(self.part.x_offset(), &bytes_of(&x))?;
                }
                Some(x) => {
                    return Err(ModelError::Invalid(format!(
                        "{} values for {n} rows of {}",
                        x.len(),
                        self.d
                    )));
                }
                None if i == 0 => {
                    return Err(ModelError::Invalid("the first block needs its rows".into()));
                }
                None => {}
            }
            self.part.enqueue_block(&env, i)?;
            self.stream.synchronize()?;
            let mut bytes = vec![0u8; n * self.d * 4];
            self.part.scratch().read(self.part.x_offset(), &mut bytes)?;
            after.push(floats(&bytes));
        }
        self.part.enqueue_finish(&env)?;
        self.stream.synchronize()?;
        self.last = Some(record);
        Ok(after)
    }

    /// The stored keys and values of the first `cells` cells of the sequence
    /// in `slot`, in attention block `i`, as the bytes on the device: for
    /// every tile a byte that says whether it is a converted entry, then per
    /// KV head the tile means of a converted entry and the rows of K and of V
    /// that hold cells.
    pub fn read_kv(&self, i: usize, slot: u32, cells: u32) -> Result<Vec<u8>, ModelError> {
        self.stream.synchronize()?;
        let mut out = Vec::new();
        for tile in 0..cells.div_ceil(ENTRY_CELLS) {
            let place = self
                .part
                .kv_place(i, slot, tile)
                .ok_or_else(|| ModelError::Invalid(format!("block {i} is not attention")))?;
            let rows = (cells - tile * ENTRY_CELLS).min(ENTRY_CELLS) as u64;
            let geo = place.geo;
            let d = u64::from(geo.head_dim);
            out.push(u8::from(place.converted));
            let mut take = |buffer: &B::DeviceBuffer, at: u64, len: u64| {
                let mut bytes = vec![0u8; len as usize];
                buffer.read(at, &mut bytes).map(|()| out.extend(bytes))
            };
            for head in 0..u64::from(geo.kv_heads) {
                if place.converted {
                    let base = place.offset + head * geo.converted_head_bytes();
                    let (k_mean, v_mean) = (
                        u64::from(geo.k.mean_bytes(geo.head_dim)),
                        u64::from(geo.v.mean_bytes(geo.head_dim)),
                    );
                    let (k_row, v_row) = (
                        u64::from(geo.k.row_bytes(geo.head_dim)),
                        u64::from(geo.v.row_bytes(geo.head_dim)),
                    );
                    let v_at = base + k_mean + u64::from(ENTRY_CELLS) * k_row;
                    take(&self.pages, base, k_mean + rows * k_row)?;
                    take(&self.pages, v_at, v_mean + rows * v_row)?;
                } else {
                    let exact = self.part.exact_kv().ok_or_else(|| {
                        ModelError::Invalid("an exact entry without an exact pool".into())
                    })?;
                    let base = place.offset + head * u64::from(ENTRY_CELLS) * 4 * d;
                    take(exact, base, rows * 2 * d)?;
                    take(exact, base + u64::from(ENTRY_CELLS) * 2 * d, rows * 2 * d)?;
                }
            }
        }
        Ok(out)
    }

    /// Puts the recurrent state of block `i` and `slot` on the device: the
    /// convolution windows and the delta-rule matrices in the reference's
    /// layout.
    pub fn write_recurrent_state(
        &mut self,
        i: usize,
        slot: u32,
        conv: &[f32],
        delta: &[f32],
    ) -> Result<(), ModelError> {
        let [(conv_at, conv_len), (delta_at, delta_len)] = self
            .part
            .recurrent_state_at(i, slot)
            .ok_or_else(|| ModelError::Invalid(format!("block {i} is not recurrent")))?;
        let delta_bytes = match self.state {
            StateFormat::F32 => bytes_of(delta),
            StateFormat::F16 => {
                delta.iter().flat_map(|v| ares_quant::f32_to_f16(*v).to_le_bytes()).collect()
            }
        };
        if conv.len() as u64 * 4 != conv_len || delta_bytes.len() as u64 != delta_len {
            return Err(ModelError::Invalid(format!(
                "state of {} and {} values for a block that keeps {conv_len} and {delta_len} bytes",
                conv.len(),
                delta.len()
            )));
        }
        self.part.state().write(conv_at, &bytes_of(conv))?;
        self.part.state().write(delta_at, &delta_bytes)?;
        Ok(())
    }

    /// Reads the recurrent state of block `i` and `slot` back: convolution
    /// windows and delta-rule matrices as f32.
    pub fn read_recurrent_state(
        &self,
        i: usize,
        slot: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let [(conv_at, conv_len), (delta_at, delta_len)] = self
            .part
            .recurrent_state_at(i, slot)
            .ok_or_else(|| ModelError::Invalid(format!("block {i} is not recurrent")))?;
        self.stream.synchronize()?;
        let mut conv = vec![0u8; conv_len as usize];
        let mut delta = vec![0u8; delta_len as usize];
        self.part.state().read(conv_at, &mut conv)?;
        self.part.state().read(delta_at, &mut delta)?;
        let delta = match self.state {
            StateFormat::F32 => floats(&delta),
            StateFormat::F16 => delta
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| ares_quant::f16_to_f32(u16::from_le_bytes(*b)))
                .collect(),
        };
        Ok((floats(&conv), delta))
    }

    /// Writes the keys and values of the first cells of the sequence in
    /// `slot` into the pool of attention block `i`, in the model's K/V
    /// formats: `k` and `v` are `[cell][kv head][head_dim]`.
    pub fn write_kv(
        &mut self,
        i: usize,
        slot: u32,
        cells: u32,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), ModelError> {
        if cells == 0 {
            return Ok(());
        }
        let k_dev = B::DeviceBuffer::new(&self.device, (k.len() * 4) as u64)?;
        let v_dev = B::DeviceBuffer::new(&self.device, (v.len() * 4) as u64)?;
        k_dev.write(0, &bytes_of(k))?;
        v_dev.write(0, &bytes_of(v))?;
        self.part.write_kv(
            &self.stream,
            self.tables.ptr(),
            self.pages.ptr(),
            i,
            slot,
            0,
            cells,
            k_dev.ptr(),
            v_dev.ptr(),
        )
    }

    /// Adds the device time of the last step to the profile, if the part
    /// keeps one.
    pub fn flush_profile(&mut self) -> Result<(), ModelError> {
        self.stream.synchronize()?;
        self.part.flush_profile()
    }
}

impl<A: DenseArchitecture> Harness<Cuda, A> {
    /// The device time of one step of `segments` three ways, `repeats` times each in turn:
    /// launched kernel by kernel on the stream, as the part runs it (its blocks in pieces
    /// recorded as CUDA graphs, [`Part::set_graphs`]), and recorded whole into one graph. A
    /// measurement and nothing else: every launch runs the step again on the same cells, so
    /// what the part holds afterwards is no sequence's.
    pub fn graph_probe(
        &mut self,
        segments: &[Segment],
        tokens: &[u32],
        out_rows: &[u32],
        repeats: usize,
    ) -> Result<GraphProbe, ModelError> {
        let record = StepRecord::new(segments, tokens, None, out_rows)?;
        self.part.set_rotary(Vec::new());
        let dims = self.upload(&record)?;
        let env = StepEnv {
            trees: &[],
            tree_parents: &[],
            stream: &self.stream,
            step: self.record.ptr(),
            dims,
            tokens,
            segments,
            tables: self.tables.ptr(),
            pages: self.pages.ptr(),
            exchange: None,
            replay: &[],
        };
        let (start, end) =
            (ares_cuda::Event::timed(&self.device)?, ares_cuda::Event::timed(&self.device)?);
        let mut probe = GraphProbe::default();
        // Once each way first: what the part allocates and instantiates for this shape.
        for graphs in [false, true] {
            self.part.set_graphs(graphs);
            self.part.enqueue(&env)?;
            self.stream.synchronize()?;
        }
        let mut exec: Option<ares_cuda::GraphExec> = None;
        let result = (|| {
            for _ in 0..repeats {
                for (graphs, ms, enqueue_ms) in [
                    (false, &mut probe.stream_ms, &mut probe.enqueue_ms),
                    (true, &mut probe.pieces_ms, &mut probe.pieces_enqueue_ms),
                ] {
                    self.part.set_graphs(graphs);
                    start.record(&self.stream)?;
                    let began = std::time::Instant::now();
                    self.part.enqueue(&env)?;
                    enqueue_ms.push(began.elapsed().as_secs_f64() * 1e3);
                    end.record(&self.stream)?;
                    end.synchronize()?;
                    ms.push(end.elapsed_ms_since(&start)?);
                }

                self.part.set_graphs(false);
                let began = std::time::Instant::now();
                self.stream.begin_capture()?;
                let enqueued = self.part.enqueue(&env);
                let graph = self.stream.end_capture()?;
                enqueued?;
                probe.capture_ms.push(began.elapsed().as_secs_f64() * 1e3);
                probe.nodes = graph.nodes()?;
                let began = std::time::Instant::now();
                match &exec {
                    Some(exec) if exec.update(&graph)? => {
                        probe.update_ms.push(began.elapsed().as_secs_f64() * 1e3);
                    }
                    _ => {
                        let made = graph.instantiate()?;
                        made.upload(&self.stream)?;
                        probe.instantiate_ms = began.elapsed().as_secs_f64() * 1e3;
                        exec = Some(made);
                    }
                }
                self.stream.synchronize()?;
                let Some(exec) = &exec else { unreachable!("instantiated above") };
                start.record(&self.stream)?;
                exec.launch(&self.stream)?;
                end.record(&self.stream)?;
                end.synchronize()?;
                probe.graph_ms.push(end.elapsed_ms_since(&start)?);
            }
            Ok::<(), ModelError>(())
        })();
        self.part.set_graphs(true);
        result.map(|()| probe)
    }
}

/// What [`Harness::graph_probe`] measured: device milliseconds of each run of the step
/// launched kernel by kernel, in the part's pieces of graphs and as one graph; the one graph's
/// nodes; and the host's milliseconds to enqueue the step kernel by kernel and in pieces, to
/// record it whole, to instantiate that graph (once) and to update its instance from a graph
/// recorded again.
#[derive(Clone, Debug, Default)]
pub struct GraphProbe {
    pub stream_ms: Vec<f32>,
    pub pieces_ms: Vec<f32>,
    pub graph_ms: Vec<f32>,
    pub nodes: usize,
    pub enqueue_ms: Vec<f64>,
    pub pieces_enqueue_ms: Vec<f64>,
    pub capture_ms: Vec<f64>,
    pub instantiate_ms: f64,
    pub update_ms: Vec<f64>,
}
