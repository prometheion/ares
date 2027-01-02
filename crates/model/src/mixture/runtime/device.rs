//! One device's part as the runtime drives it: the [`DeviceModel`] that turns
//! the runtime's step into the part's, its layers enqueued through the
//! [`Flow`] the device threads share.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ares_api::DriveReads;
use ares_gpu::{DevicePtr, MAX_BATCH, StepRecord};
use ares_runtime::{
    DeviceModel, DeviceTransfer, Logits, ModelDrafts, ModelError, Pick, SequenceFault, StepContext,
    TowerJob, TransferContext,
};

use super::super::flow::{Flow, Routing, Served, Turn, drives_line, profile_line, wide_layer};
use super::super::invalid;
use super::super::misses::SpanPicks;
use super::super::mtp::MtpBlock;
use super::super::part::{Part, StepEnv};
use super::super::resume::Resume;
use super::Mixture;
use super::pass::PassRun;
use crate::blocks::mtp::MtpStep;
use crate::blocks::rows::{self, HostTable};
use crate::blocks::step::{self, DrafterIds, Drafters, StepInputs};
use crate::mixture::backend::prelude::*;
use crate::pipeline::{self, step::Settle};
use crate::vision::TowerAt;
use ares_gpu::Cuda;

/// A part behind the runtime's interface.
pub(super) struct MixtureDevice<B: MixtureGpu = Cuda> {
    /// The image tower, on the part that runs it.
    pub(super) tower: Option<TowerAt<B>>,
    pub(super) index: usize,
    pub(super) devices: usize,
    /// Whether the devices hold a range of layers each (and hand the residual
    /// over) rather than share every layer.
    pub(super) by_layers: bool,
    /// The layers of the model, on all parts.
    pub(super) model_layers: usize,
    pub(super) n_vocab: u32,
    /// Values of one row of the residual streams.
    pub(super) wide: u32,
    /// Exchanges between a mixer and its worker per step.
    pub(super) per_step: u32,
    /// Whether this part keeps the sequences the n-gram table is read for.
    pub(super) drives_ngram: bool,
    pub(super) routing: Routing,
    /// Whether the model's drafters offer best-first trees.
    pub(super) trees: bool,
    pub(super) part: Part<B>,
    pub(super) flow: Arc<Flow<B>>,
    /// The step being enqueued as the record says it, kept to reuse the
    /// memory, and the ids the record names the model's drafters by.
    pub(super) inputs: StepInputs,
    pub(super) ids: DrafterIds,
    pub(super) out_rows: Vec<u32>,
    pub(super) accepted: Vec<u32>,
    /// The draft windows of the step before, as (slot, first row), which the
    /// record of this step says the outcome of.
    pub(super) windows: Vec<(u32, u32)>,
    /// The step that ended last: its segments as (slot, direct, rows, first
    /// row), and its wanted rows.
    pub(super) shape: Vec<(u32, bool, u32, u32)>,
    /// The model's MTP block, on the part that holds the output head.
    pub(super) mtp: Option<MtpBlock<B>>,
    /// The embedding rows, for the DFlash drafter's newest tokens, on the part
    /// that holds it.
    pub(super) dflash_embedding: Option<Arc<HostTable>>,
    /// For tests: where the last steps' fused tap rows go.
    fused_watch: Option<super::DflashFused>,
    /// Rows of the step whose fused taps are read by `fused_watch`.
    last_rows: u32,
    /// Where the part left the residual of the rows of its last step.
    pub(super) residual: Option<DevicePtr>,
    /// The host's copy of the picks of a pass's layer, for the part that routes: taken
    /// when the part is opened, for the widest pass.
    pub(super) picks: Option<Arc<SpanPicks<B>>>,
    /// The pass this part paused, and whether the step that ended last was paused.
    pub(super) pass_run: Option<PassRun<B>>,
    pub(super) paused: bool,
    /// The step being run only drafts.
    pub(super) only_drafts: bool,
    /// The commit records of the draft window segments of the step before.
    commits: Vec<step::WindowOutcome>,
    /// The record being run has no rows: the commit and the copies alone.
    pub(super) copies_only: bool,
    /// The checkpoints of the prefix cache on this device.
    pub(super) resume: Resume<B>,
    /// The sequences a check of this part found wrong in the step being run
    /// ([`DeviceModel::sequence_faults`]).
    pub(super) faults: Vec<SequenceFault>,
    /// For the step profile ([`DeviceModel::profile_note`]): when the step being run was
    /// enqueued, the steps that only drafted since the last line and their time, and how the
    /// misses had been served at that line (`None` before the first step).
    began: Instant,
    drafting: (u32, Duration),
    noted: Option<Served>,
    /// What the drives had given at the last line of the step profile.
    noted_drives: Vec<DriveReads>,
}

impl<B: MixtureGpu> MixtureDevice<B> {
    /// The part of device `index` of `model`, opened: its routing, the flow the
    /// device threads share, its checkpoints, and what of the image tower and
    /// the drafters it holds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        model: &Mixture<B>,
        index: usize,
        part: Part<B>,
        flow: Arc<Flow<B>>,
        routing: Routing,
        resume: Resume<B>,
        tower: Option<TowerAt<B>>,
        mtp: Option<MtpBlock<B>>,
        dflash_embedding: Option<Arc<HostTable>>,
    ) -> Self {
        let (c, o) = (&model.shape, &model.opts.part);
        Self {
            tower,
            index,
            devices: model.placement.n_devices(),
            by_layers: model.placement.tensor.is_none(),
            model_layers: c.n_layer(),
            n_vocab: c.n_vocab as u32,
            wide: c.wide() as u32,
            // A pass numbers the exchanges of its pieces from the step's base: a block of
            // eight per layer and micro-batch, and one layer more for its end.
            per_step: 8
                * (c.n_layer() as u32 + 1)
                * (flow.pass_rows.div_ceil(o.own_rows().max(1)) + 2),
            mtp,
            inputs: StepInputs::default(),
            ids: DrafterIds::new(model.mtp.is_some(), model.dflash.is_some()),
            dflash_embedding,
            fused_watch: model.dflash_fused.clone(),
            last_rows: 0,
            residual: None,
            picks: None,
            pass_run: None,
            paused: false,
            only_drafts: false,
            commits: Vec::new(),
            copies_only: false,
            drives_ngram: part.ngram_layer().is_some(),
            routing,
            trees: o.trees,
            part,
            flow,
            out_rows: Vec::new(),
            accepted: Vec::new(),
            windows: Vec::new(),
            shape: Vec::new(),
            resume,
            faults: Vec::new(),
            began: Instant::now(),
            drafting: (0, Duration::ZERO),
            noted: None,
            noted_drives: Vec::new(),
        }
    }

    /// The drafters of this part: the step's one list is the MTP block's when
    /// the device has it (the DFlash drafter writes its drafts into it), else
    /// the DFlash drafter's.
    fn drafters(&self) -> Drafters<'_, B> {
        Drafters {
            mtp: self.mtp.as_ref().map(MtpBlock::driver),
            dflash: self.part.dflash(),
            away: self.part.dflash_away_list(),
            trees: self.trees,
        }
    }
}

impl<B: MixtureGpu> std::fmt::Debug for MixtureDevice<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MixtureDevice").field("index", &self.index).finish_non_exhaustive()
    }
}

impl<B: MixtureGpu> Drop for MixtureDevice<B> {
    fn drop(&mut self) {
        // The flags go with the part: no thread writes them from here on.
        self.flow.close_exit(self.index);
    }
}

impl<B: MixtureGpu> MixtureDevice<B> {
    /// The kernels of this part that wait for the other part's can be let go from now on
    /// ([`Flow::drain`]).
    pub(super) fn open_exit(&self, device: &B::Device) -> Result<(), ModelError> {
        // SAFETY: the part is this device's own, and `drop` closes the exit before it goes.
        unsafe { self.flow.open_exit(self.index, &self.part, device, self.per_step) }
    }

    fn enqueue_step(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let record = &step.record;
        let stream = step.stream;
        let rows = record.rows();
        self.last_rows = rows;
        self.copies_only = rows == 0;
        self.faults.clear();
        self.part.set_lora_step(
            (rows > 0)
                .then(|| {
                    record
                        .lora_section()
                        .map(|(at, count)| (step.record_on_device.offset(at as u64), count))
                })
                .flatten(),
            record.lora_active(),
        );
        if rows == 0 {
            return self.enqueue_copies_alone(step);
        }
        self.inputs.read(record, self.ids, self.n_vocab)?;
        // The rows' rotary positions where they are not their cells (a
        // sequence with images): the step's record and the MTP block's take
        // them.
        if let Some(block) = &mut self.mtp {
            block.set_rotary(self.inputs.rotary.clone());
        }
        self.out_rows.clear();
        for run in 0..record.runs() {
            let (first, count) = record.run(run);
            self.out_rows.extend(first..first + count);
        }
        // The step begins for the store: the MTP block routes in it before
        // any layer of the model. The number of the step marks its route
        // records and its exchanges: a kernel waits for a flag that is behind
        // the number, and the flags start at 0, so no step may be numbered 0
        // (the conductor's first warm-up record is).
        let number = u64::from(record.step()) + 1;
        // The windows whose rows past the first verify drafts; a step that
        // only drafts runs none of the model's rows and is no step of the
        // store.
        let windows: Vec<(u32, u32)> =
            self.inputs.segments.iter().filter(|s| !s.direct).map(|s| (s.row0, s.n_rows)).collect();
        let worth: Option<Vec<f32>> = record
            .row_worth(0)
            .map(|_| (0..rows).map(|row| record.row_worth(row).unwrap_or(0.0)).collect());
        self.only_drafts = record.drafts_only();
        let windows = (!self.only_drafts).then_some((windows.as_slice(), worth.as_deref()));
        // A prompt wider than the parts' own scratch is read layer by layer; a record may
        // give up the pass a step before paused, or go on with it.
        self.paused = false;
        if record.gives_up_paused() {
            self.give_up_pass();
        }
        let pass = self.pass_of(step)?;
        if let Some(fault) = self.flow.begin(
            number,
            rows,
            &self.inputs.tokens,
            windows,
            self.index,
            stream,
            pass.as_ref(),
        )? {
            SequenceFault::add_to(&mut self.faults, fault);
        }
        if !self.only_drafts {
            self.flow.look_ahead(&mut self.part, self.index, rows, stream)?;
        }
        // What this part keeps of a pass that has ended, or that another pass of the same
        // rows has taken the loan of, goes; a paused pass goes on.
        self.forget_ended_pass();
        let resumes = self.resumes(pass.as_ref());
        self.part.set_lent(self.flow.lent(self.index));

        // The commit of the step before, the pages, the tables, the MTP block's following
        // and the copies of the prefix cache (`pipeline::step`).
        pipeline::step::settle(self, record, step)?;
        // The places of the saves inside a pass are locked here, where a step's saves lock
        // theirs: not between the pass's micro-batches (`Resume::hold`).
        for i in 0..record.inner_saves() {
            let save = record.inner_save(i);
            self.resume.hold(save.slot, save.place)?;
        }

        // A step that only drafts: the chains, and nothing of the model. It
        // leaves no window for the next record to commit.
        if record.drafts_only() {
            let tokens = step.record_on_device.offset(record.tokens_offset());
            if let Some(block) = &mut self.mtp {
                let chains = std::mem::take(&mut self.inputs.chains);
                let step = MtpStep { tokens, chains, chances: record.draft_chances() };
                block.step(
                    stream,
                    &self.inputs.segments,
                    &self.inputs.tokens,
                    &self.inputs.replay,
                    Some(step),
                    true,
                )?;
            }
            // The DFlash drafter's passes, into the step's one list: the MTP
            // block's when it is on this device too.
            if !self.inputs.passes.is_empty() && self.part.dflash().is_some() {
                let table = self
                    .dflash_embedding
                    .as_ref()
                    .ok_or_else(|| invalid("the DFlash drafter is on another part"))?;
                let n = self.part.n_embd() as usize;
                let embed = |token: u32| {
                    let mut out = vec![0f32; n];
                    // A token past the table is zeros, as the model's rows are.
                    let _ = table.decode(token, &mut out);
                    out
                };
                let list = self.mtp.as_ref().map(MtpBlock::list);
                self.part.dflash_pass(stream, tokens, &self.inputs.passes, &embed, list)?;
            } else {
                self.part.dflash_no_pass();
            }
            self.windows.clear();
            return Ok(None);
        }
        self.part.dflash_no_pass();

        // The newest cell of every sequence in the MTP block. Its chains run
        // in a step that only drafts: the rows that verify them have their
        // tokens, which every device thread needs.
        if !self.inputs.chains.is_empty() {
            return Err(invalid("the MTP block's chains run in a step that only drafts"));
        }
        // (A pass's rows are followed by the block after the pass, micro-batch by
        // micro-batch.)
        if let Some(block) = self.mtp.as_mut().filter(|_| pass.is_none()) {
            block.step(
                stream,
                &self.inputs.segments,
                &self.inputs.tokens,
                &self.inputs.replay,
                None,
                false,
            )?;
        }

        // The rows of the n-gram table, and where the sequences are now (a pass that goes on
        // read its rows when it started).
        if self.drives_ngram && !resumes {
            let mut ngram = self.flow.lock_ngram();
            let mut parts = Vec::with_capacity(self.inputs.segments.len());
            let mut windows = Vec::with_capacity(self.inputs.segments.len());
            // The rows of a sequence start at its canonical cells: a tree's
            // rows are best first from the window's first cell.
            let mut begun: Vec<u32> = Vec::new();
            for (i, s) in self.inputs.segments.iter().enumerate() {
                if !begun.contains(&s.slot) {
                    if let Some(fault) = ngram.begin_sequence(s.slot, s.pos0 as u32)? {
                        SequenceFault::add_to(&mut self.faults, fault);
                    }
                    begun.push(s.slot);
                }
                let rows = s.row0 as usize..(s.row0 + s.n_rows) as usize;
                let tree = self.inputs.trees.get(i).copied().unwrap_or(false);
                let parents = tree.then(|| &self.inputs.tree_parents[rows.clone()]);
                let tokens = &self.inputs.tokens[rows];
                parts.push((s.slot, tokens, parents));
                windows.push((s.slot, s.row0, tree, tokens));
            }
            ngram.ask_parts(&parts)?;
            for (slot, row0, tree, tokens) in windows {
                let direct = self.inputs.segments.iter().any(|s| s.slot == slot && s.direct);
                if direct {
                    ngram.advance(slot, tokens);
                } else if tree {
                    ngram.hold_tree(slot, row0, tokens);
                } else {
                    ngram.hold(slot, tokens);
                }
            }
            // The rows of a prompt's next step, behind this step's own.
            ngram.read_hint()?;
        }
        self.windows.clear();
        self.windows
            .extend(self.inputs.segments.iter().filter(|s| !s.direct).map(|s| (s.slot, s.row0)));
        self.shape.clear();
        self.shape
            .extend(self.inputs.segments.iter().map(|s| (s.slot, s.direct, s.n_rows, s.row0)));
        if let Some(key) = pass {
            return self.enqueue_pass(step, key, number as u32);
        }

        // The residual streams start from the embeddings, which the part that
        // embeds stages and gathers itself (`blocks/rows.rs`).
        // The rows of the step's image cells, copied over the gathered ones by
        // the part that embeds.
        self.part.splice_rows(rows::image_splices(record, step.image_stage, self.part.n_embd()));
        let rotary = (!self.inputs.rotary.is_empty()).then_some(self.inputs.rotary.as_slice());
        let has_trees = self.inputs.trees.iter().any(|&tree| tree);
        let mut host = StepRecord::new_with_trees(
            &self.inputs.segments,
            &self.inputs.tokens,
            rotary,
            &self.out_rows,
            &self.inputs.trees,
        )?;
        for (i, s) in self.inputs.segments.iter().enumerate() {
            if self.inputs.replay.iter().any(|r| r.contains(&s.row0)) {
                host.mark_replay(i)?;
            }
            if self.inputs.trees.get(i).copied().unwrap_or(false) {
                host.mark_tree(i)?;
            }
        }
        if has_trees {
            host.set_tree_arrays(&self.inputs.tree_parents, &self.inputs.tree_steps);
        }
        let (segments, tokens, replay) =
            (&self.inputs.segments, &self.inputs.tokens, &self.inputs.replay);

        // The step: every layer, with the host serving the store behind it.
        let (token, xbase) =
            (number as u32, (number as u32).wrapping_mul(self.per_step).wrapping_add(1));
        macro_rules! env {
            ($fetched:expr, $inbound:expr) => {
                StepEnv {
                    trees: &self.inputs.trees,
                    tree_parents: &self.inputs.tree_parents,
                    stream,
                    record: &host,
                    segments,
                    token,
                    tokens,
                    ngram: $fetched,
                    inbound: $inbound,
                    xbase,
                    pools: step.pages,
                    replay,
                }
            };
        }
        if self.by_layers && self.index > 0 && self.part.has_taps() {
            // The drafter on this part reads the taps of the devices before it: it is begun
            // before they arrive, and they go to it before the residual of the same rows.
            self.part.dflash_begin(&env!(None, None))?;
            self.part.receive_taps(step.links, stream, rows)?;
            let inbound = step.links.receive(self.index - 1, stream)?;
            self.part.begin(&env!(None, Some(inbound)))?;
            step.links.release(self.index - 1, stream)?;
        } else {
            let inbound = if self.by_layers && self.index > 0 {
                Some(step.links.receive(self.index - 1, stream)?)
            } else {
                None
            };
            self.part.begin(&env!(None, inbound))?;
            self.part.dflash_begin(&env!(None, None))?;
            if inbound.is_some() {
                step.links.release(self.index - 1, stream)?;
            }
        }
        let mut fetched: Option<Vec<u8>> = None;
        let ngram_at = self.part.ngram_layer();
        // A step of few rows: its layers in pieces recorded as CUDA graphs (#219).
        let recorded = self.part.records_layers(stream, rows);
        if recorded {
            for piece in self.part.layer_pieces() {
                if ngram_at.is_some_and(|at| piece.contains(&at)) && fetched.is_none() {
                    fetched = Some(self.flow.await_rows()?);
                }
                let env = env!(fetched.as_deref(), None);
                self.flow.enqueue_piece(&mut self.part, self.index, &env, piece)?;
                self.flow.pump()?;
            }
        }
        for i in (0..self.part.n_layers()).filter(|_| !recorded) {
            if ngram_at == Some(i) && fetched.is_none() {
                fetched = Some(self.flow.await_rows()?);
            }
            let env = env!(fetched.as_deref(), None);
            self.flow.enqueue_layer(&mut self.part, self.index, &env, i)?;
            if rows > MAX_BATCH {
                let part = &mut self.part;
                let (index, routing) = (self.index, &self.routing);
                let turn = Turn { part, index, env: &env, routing, pass: false };
                wide_layer(&self.flow, i, &mut [turn])?;
                // A wide step that is not a pass says how far it has got (#86): the host is
                // through a layer once the device has routed it and the layer's experts are
                // brought, so the model's layers before and this part's so far are done. Under
                // a split the most of the devices' counts is the step's.
                let done = (self.part.layer_range().start + i + 1) as u64;
                let share = ares_runtime::share_of(done, self.model_layers as u64);
                step.share.fetch_max(share, Ordering::Relaxed);
            }
            self.flow.pump()?;
        }
        let n_out = self.part.end(&env!(fetched.as_deref(), None))?;
        self.part.dflash_inject(stream)?;
        if self.mtp.is_some() {
            self.residual = Some(self.part.residual());
        }
        if self.by_layers && self.index + 1 < self.devices {
            self.part.send_taps(step.links, stream, rows)?;
            step.links.send(self.index, stream, self.part.residual(), rows * self.wide)?;
        }
        Ok((n_out > 0 && self.part.has_head()).then(|| Logits {
            ptr: self.part.head_logits(),
            stride: self.n_vocab,
            first_token: 0,
        }))
    }

    /// A record without rows (the saves that wait for a record when the engine
    /// ends, #81, and the rows the MTP block has yet to follow when it idles,
    /// #570): the start of a step (`pipeline::step`: the commit of the step
    /// before, the pages freed, the tables, the MTP block's following and the
    /// copies of the prefix cache) and nothing of the model. It is no step of
    /// the store.
    fn enqueue_copies_alone(
        &mut self,
        step: &StepContext<'_, B>,
    ) -> Result<Option<Logits>, ModelError> {
        let record = &step.record;
        self.paused = false;
        // The sequence of a paused pass is gone: whichever record comes next gives its pass
        // up, with rows or without.
        if record.gives_up_paused() {
            self.give_up_pass();
        }
        pipeline::step::settle(self, record, step)?;
        self.windows.clear();
        Ok(None)
    }

    fn wait_step(&mut self, end: &B::Event) -> Result<(), ModelError> {
        let flow = &self.flow;
        flow.wait_for(end, "a device ran the step")?;
        if self.copies_only {
            return Ok(());
        }
        // A step that only drafts runs none of the model's rows: the buffer still holds the
        // fused rows of the model step before, not this step's.
        if let Some(watch) = &self.fused_watch
            && let Some(drafter) = self.part.dflash()
            && !self.only_drafts
            && self.last_rows > 0
        {
            let (buffer, at) = drafter.fused_rows();
            let n = self.last_rows as usize * self.part.n_embd() as usize;
            let mut bytes = vec![0u8; n * 4];
            buffer.read(at, &mut bytes)?;
            let values: Vec<f32> =
                bytes.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            watch.lock().unwrap_or_else(|e| e.into_inner()).push((self.last_rows, values));
        }
        // Every route record of this part is with the store.
        flow.follow(self.index)?;
        // The MTP block's chains of a step that only drafts made their drafts
        // on the device; the round after it verifies them, or the first of
        // them, and the rows of the n-gram table its rows need are read now,
        // while the conductor decides.
        if let Some(block) = self.mtp.as_mut().filter(|_| self.only_drafts) {
            // What the links picked is heat of the block's layer in the store.
            flow.drafter_picked(&block.take_picks());
            let chains = block.chains();
            let next: Vec<(u32, &[u32])> =
                chains.iter().map(|(slot, tokens)| (*slot, tokens.as_slice())).collect();
            // A failed read ahead costs nothing but the read of the step.
            let _ = flow.lock_ngram().expect(&next);
        }
        flow.finish(!self.only_drafts)
    }
}

impl<B: MixtureGpu> Settle<StepContext<'_, B>> for MixtureDevice<B> {
    fn commit(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        // The draft windows of the step before: how many rows count.
        if !self.part.has_deferred() {
            return Ok(());
        }
        let injects: Vec<crate::dflash::TreeInject> = (0..step.record.commits())
            .map(|i| step.record.commit(i))
            .filter(|c| c.tree && !c.path.is_empty())
            .map(|c| crate::dflash::TreeInject {
                slot: c.slot,
                rows: c.path.clone(),
                position: c.position,
            })
            .collect();
        self.part.dflash_tree_commit(step.kernels, step.stream, &injects)?;
        self.accepted.clear();
        self.commits.clear();
        for &(slot, row0) in &self.windows {
            let commit = step::outcome(&step.record, slot, row0)
                .ok_or_else(|| invalid(format!("no outcome for the window of slot {slot}")))?;
            self.accepted.push(commit.accepted);
            self.commits.push(commit);
        }
        self.part.enqueue_commit(step.stream, &self.accepted, &self.commits, step.pages)?;
        if self.drives_ngram {
            let paths: Vec<Option<&[u32]>> = self
                .commits
                .iter()
                .map(|c| (!c.path.is_empty()).then_some(c.path.as_slice()))
                .collect();
            self.flow.lock_ngram().settle_with_paths(&self.accepted, &paths)?;
        }
        Ok(())
    }

    fn release(&mut self, pages: &[u32]) {
        self.part.release_pages(pages.iter().copied());
        if let Some(block) = &mut self.mtp {
            block.release_pages(pages);
        }
    }

    fn update_table(
        &mut self,
        step: &StepContext<'_, B>,
        slot: u32,
        first: u32,
        entries: &[u32],
    ) -> Result<(), ModelError> {
        if self.part.has_attention() {
            self.part.update_table(step.stream, slot, first, entries.iter().copied())?;
        }
        if let Some(block) = &mut self.mtp {
            block.update_table(step.stream, slot, first, entries.iter().copied())?;
        }
        Ok(())
    }

    fn follow(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        if let (Some(block), Some(residual)) = (&mut self.mtp, self.residual.take()) {
            let record = &step.record;
            let outcome = |slot: u32, row0: u32| step::accepted(record, slot, row0);
            block.follow(step.stream, &outcome, residual)?;
        }
        Ok(())
    }

    fn copies(&mut self, step: &StepContext<'_, B>) -> Result<(), ModelError> {
        self.resume.copies(
            step.stream,
            step.pages,
            &step.record,
            &mut self.part,
            self.mtp.as_mut(),
            &self.flow,
        )
    }
}

impl<B: MixtureGpu> DeviceModel<B> for MixtureDevice<B> {
    fn logit_tokens(&self) -> DevicePtr {
        self.part.head_tokens()
    }

    fn logits_per_row(&self) -> u32 {
        if self.part.has_head() { self.n_vocab } else { 0 }
    }

    fn tower(&mut self, stream: &B::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        match &mut self.tower {
            Some(tower) => tower.run(stream, job),
            None => Err(invalid("this part has no image tower")),
        }
    }

    fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        self.began = Instant::now();
        if self.index == 0 && self.noted.is_none() {
            // The first line of the step profile counts from its first step on, not what the
            // load did.
            self.flow.host.take();
            self.noted = Some(self.flow.served());
            self.noted_drives = self.flow.drive_reads();
        }
        let result = self.enqueue_step(step);
        if result.is_err() {
            self.flow.fail();
        }
        result
    }

    fn wait(&mut self, end: &B::Event) -> Result<(), ModelError> {
        let result = self.wait_step(end);
        if result.is_err() {
            self.flow.fail();
        }
        if self.only_drafts && !self.copies_only {
            self.drafting.0 += 1;
            self.drafting.1 += self.began.elapsed();
        }
        result
    }

    /// The host's time and the misses are those of all parts together, so the first part says
    /// them.
    fn profile_note(&mut self, steps: u32) -> Option<String> {
        let drafting = std::mem::take(&mut self.drafting);
        if self.index > 0 {
            return None;
        }
        let served = self.flow.served();
        let then = self.noted.replace(served).unwrap_or(served);
        let drives = self.flow.drive_reads();
        let given = drives_line(steps, &self.noted_drives, &drives);
        self.noted_drives = drives;
        let host = self.flow.host.take();
        Some(profile_line(steps, self.model_layers, host, drafting, then, served) + &given)
    }

    fn picked(&mut self, picks: &[Pick]) {
        // Every sequence most likely goes on with the token it just picked:
        // the rows of the table for that step are asked for now, before the
        // conductor has decided anything.
        let one_each = picks.len() == self.shape.len()
            && self
                .shape
                .iter()
                .zip(&self.out_rows)
                .all(|(&(_, direct, rows, row0), &out)| direct && out == row0 + rows - 1);
        if !one_each {
            return;
        }
        let next: Vec<(u32, [u32; 1])> =
            self.shape.iter().zip(picks).map(|(&(slot, ..), pick)| (slot, [pick.token])).collect();
        let next: Vec<(u32, &[u32])> =
            next.iter().map(|(slot, token)| (*slot, token.as_slice())).collect();
        // A failed read ahead costs nothing but the read of the step.
        let _ = self.flow.lock_ngram().expect(&next);
    }

    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.drafters().drafted()
    }

    fn transfer(
        &mut self,
        cx: &TransferContext<'_, B>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        // A page that comes in is in use from now on, before a step's tables
        // name it: the piece of the far pool it lies in is not given back.
        match item.kind {
            ares_runtime::TransferKind::PageIn => self.flow.page_came_in(item.object),
            ares_runtime::TransferKind::PageMove { to } => self.flow.page_came_in(to),
            _ => {}
        }
        self.resume.transfer(cx.stream, cx.pages, item, &mut self.part, self.mtp.as_mut())
    }

    fn model_draft_ms(&mut self) -> f64 {
        step::draft_ms(self.mtp.as_mut().map(MtpBlock::driver_mut), self.part.dflash_mut())
    }

    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.drafters().probs(out);
    }

    fn model_draft_tree(&mut self, out: &mut Vec<ares_runtime::DraftTreeNode>) {
        self.drafters().tree(out);
    }

    fn paused(&self) -> bool {
        self.paused
    }

    /// The other parts' waits of the step give up at once: a step that failed where this
    /// part did not see it (a panic in it) leaves the flow not knowing, and the other parts
    /// waited until their step stood still for its limit. Nothing of the step waits on this
    /// device any more, for the host or for the other device, when this returns.
    fn step_failed(&mut self, stream: &B::Stream) {
        self.flow.fail();
        self.flow.drain(|| stream.is_idle().unwrap_or(true));
    }

    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        // The wide steps' faults are the feed's, which every part shares: the first part asked
        // takes them.
        for fault in self.flow.lock_feed().take_faults() {
            SequenceFault::add_to(&mut self.faults, fault);
        }
        // The places the RAM limit had no room for: those requests end for lack of memory.
        self.resume.take_refused(&mut self.faults);
        out.append(&mut self.faults);
    }

    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        // The store left rows that verify drafts without an expert only the
        // file held; every part reports what the store knows when it has
        // ended, and the last to end knows all of it. A step that only
        // drafted has no rows.
        if self.only_drafts || self.copies_only {
            return;
        }
        let left = self.flow.lock_feed().store.rows_left();
        out.extend((0..32).filter(|row| left >> row & 1 != 0));
    }

    fn graph_counts(&self) -> ares_runtime::GraphCounts {
        self.part.graph_counts()
    }
}
