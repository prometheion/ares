//! A model that fails on purpose, to see that a failure of a device thread
//! reaches the caller as an error that names the device and the cause, and
//! that nothing waits for ever for a thread that is gone.

use ares_api::{EngineError, ModelCard, Prompt};
use ares_state::PageLayout;

use super::FaultWatch;
use crate::exec::{Pick, SequenceFault};
use crate::model::{
    ContextSpec, DeviceContext, DeviceModel, DeviceTransfer, Durable, EncodedPrompt, FarPages,
    FarPrice, GraphCounts, LinkSpec, Logits, Model, ModelDrafts, ModelError, PrefixCache, Split,
    StepContext, TowerJob, TransferContext, Vision,
};
use crate::record::RecordView;

/// How the part fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// The part is built and then the call to `open` fails (an allocation
    /// after the model's own, say).
    Open,
    /// The part's `enqueue` returns an error, before it has enqueued
    /// anything of the step: the other devices of a split have enqueued
    /// their halves, and their kernels wait for this one's.
    Error,
    /// The part's `enqueue` panics, where panics unwind (not in the release
    /// profile, which aborts).
    Panic,
    /// The part's `enqueue` returns an error in the first step that is not one of the
    /// conductor's warm-up or measuring steps: while serving a request, after
    /// [`Model::measuring`] is off.
    Serving,
    /// A check of the part finds the sequences wrong that
    /// [`FaultWatch::new`](super::FaultWatch::new) with `token` and `after` names, in any
    /// step: the part goes on with the step and reports a fault of each
    /// ([`DeviceModel::sequence_faults`]), as a check that names one slot does.
    Sequence { token: u32, after: u32 },
    /// The model's elastic users hold all the room the RAM limit leaves within their
    /// allowances: whenever a page beyond VRAM is in use ([`Model::far_pages`]) the limit lacks
    /// `short` bytes for its K and V ([`Model::make_room`]) until they are asked past their
    /// allowances ([`Model::make_room_past_allowances`]), which gives the room for good. The
    /// device parts do not fail.
    FarRoom { short: u64 },
}

/// What fails, where and when.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The device part that fails, as the model numbers them.
    pub device: usize,
    /// The step of that part that fails, counted from 1 by the calls of
    /// `enqueue` it has had (the runtime's own warm-up steps are the first).
    /// Ignored for [`Failure::Open`], [`Failure::Sequence`], [`Failure::FarRoom`] and
    /// [`Failure::Serving`].
    pub step: u64,
    pub how: Failure,
}

/// `M`, with one device part that fails as `fault` says and otherwise does
/// what `M`'s does.
#[derive(Debug)]
pub struct Faulty<M> {
    inner: M,
    fault: Fault,
    /// For [`Failure::FarRoom`]: the room was given past the allowances.
    given_past: std::sync::atomic::AtomicBool,
    /// Whether the conductor's warm-up or measurement steps run ([`Model::measuring`]).
    measuring: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl<M: Model> Faulty<M> {
    pub fn new(inner: M, fault: Fault) -> Self {
        Self {
            inner,
            fault,
            given_past: std::sync::atomic::AtomicBool::new(false),
            measuring: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    /// For [`Failure::FarRoom`]: whether the conductor asked past the allowances.
    pub fn given_past(&self) -> bool {
        self.given_past.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl<M: Model> Model for Faulty<M> {
    fn card(&self) -> ModelCard {
        self.inner.card()
    }

    fn vocab(&self) -> u32 {
        self.inner.vocab()
    }

    fn ends(&self, token: u32) -> bool {
        self.inner.ends(token)
    }

    fn encode(&self, prompt: &Prompt) -> Result<Vec<u32>, EngineError> {
        self.inner.encode(prompt)
    }

    fn piece(&self, token: u32, text: &mut Vec<u8>) {
        self.inner.piece(token, text);
    }

    fn context(&self) -> ContextSpec {
        self.inner.context()
    }

    fn split(&self) -> Split {
        self.inner.split()
    }

    fn devices(&self) -> usize {
        self.inner.devices()
    }

    fn links(&self) -> LinkSpec {
        self.inner.links()
    }

    fn max_rows(&self) -> u32 {
        self.inner.max_rows()
    }

    fn logit_rows(&self) -> u32 {
        self.inner.logit_rows()
    }

    fn draft_rows(&self) -> u32 {
        self.inner.draft_rows()
    }

    fn sampling(&self) -> ares_sampler::SampleParams {
        self.inner.sampling()
    }

    fn attention_span(&self) -> u32 {
        self.inner.attention_span()
    }

    fn attention_tree_rows(&self) -> Option<u32> {
        self.inner.attention_tree_rows()
    }

    fn draft_trees(&self) -> bool {
        self.inner.draft_trees()
    }

    fn drafters(&self) -> Vec<crate::Drafter> {
        self.inner.drafters()
    }

    fn drafters_paused(&self) -> bool {
        self.inner.drafters_paused()
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        self.inner.prefix_cache()
    }

    fn page_entry(&self, page: u32) -> u32 {
        self.inner.page_entry(page)
    }

    fn before_step(&self, record: &RecordView<'_>) -> Result<(), ModelError> {
        self.inner.before_step(record)
    }

    fn prompt_ahead(&self, slot: u32, position: u64, tokens: &[u32]) {
        self.inner.prompt_ahead(slot, position, tokens)
    }

    fn prompt_waits(&self, slot: u32, position: u64, before: &[u32], tokens: &[u32]) {
        self.inner.prompt_waits(slot, position, before, tokens)
    }

    fn prompt_left(&self, slot: u32) {
        self.inner.prompt_left(slot)
    }

    fn draft_ahead(&self, nodes: &[(u32, u32, f32)]) {
        self.inner.draft_ahead(nodes);
    }

    fn chat_format(&self) -> Option<ares_api::ChatFormat> {
        self.inner.chat_format()
    }

    fn durable(&self, cells_per_page: u32) -> Option<Durable> {
        self.inner.durable(cells_per_page)
    }

    fn encode_with_boundaries(
        &self,
        prompt: &Prompt,
        limit: u32,
    ) -> Result<EncodedPrompt, EngineError> {
        self.inner.encode_with_boundaries(prompt, limit)
    }

    fn expert_stats(&self) -> Option<ares_api::ExpertStats> {
        self.inner.expert_stats()
    }

    fn expert_counts(&self) -> Option<ares_api::ExpertCounts> {
        self.inner.expert_counts()
    }

    fn vram_beside_booked(&self) -> Vec<(u32, i64)> {
        self.inner.vram_beside_booked()
    }

    fn drive_reads(&self) -> Vec<ares_api::DriveReads> {
        self.inner.drive_reads()
    }

    fn model_copies(&self) -> Vec<ares_api::ModelCopy> {
        self.inner.model_copies()
    }

    fn far_pages(&self) -> Option<FarPages> {
        self.inner.far_pages()
    }

    fn far_price(&self) -> Option<FarPrice> {
        self.inner.far_price()
    }

    fn make_room(&self, live: &[bool]) -> Result<u64, ModelError> {
        if let Failure::FarRoom { short } = self.fault.how
            && !self.given_past()
            && let Some(far) = self.inner.far_pages()
            && live.iter().skip(far.first as usize).any(|l| *l)
        {
            return Ok(short);
        }
        self.inner.make_room(live)
    }

    fn make_room_past_allowances(&self, live: &[bool]) -> Result<u64, ModelError> {
        if let Failure::FarRoom { .. } = self.fault.how {
            self.given_past.store(true, std::sync::atomic::Ordering::Release);
        }
        self.inner.make_room_past_allowances(live)
    }

    fn far_page_beside(&self, free: &mut dyn Iterator<Item = u32>) -> Option<u32> {
        self.inner.far_page_beside(free)
    }

    fn make_room_for_places(&self, short: u64) -> Result<(), ModelError> {
        self.inner.make_room_for_places(short)
    }

    fn piece_multiple(&self) -> u32 {
        self.inner.piece_multiple()
    }

    fn own_rows(&self) -> u32 {
        self.inner.own_rows()
    }

    fn pauses_wide_steps(&self) -> bool {
        self.inner.pauses_wide_steps()
    }

    fn passes_read_the_drive(&self) -> bool {
        self.inner.passes_read_the_drive()
    }

    fn pinned_ram(&self) -> u64 {
        self.inner.pinned_ram()
    }

    fn prompt_rows(&self) -> u32 {
        self.inner.prompt_rows()
    }

    fn saves_inside_steps(&self) -> u32 {
        self.inner.saves_inside_steps()
    }

    fn saves_inside_every_step(&self) -> bool {
        self.inner.saves_inside_every_step()
    }

    fn steps_wait_for_fetches(&self) -> bool {
        self.inner.steps_wait_for_fetches()
    }

    fn vision(&self) -> Option<Vision> {
        self.inner.vision()
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        self.inner.page_layout(cells_per_page)
    }

    fn abandon(&self, part: usize) {
        self.inner.abandon(part);
    }

    fn measuring(&self, on: bool) {
        self.measuring.store(on, std::sync::atomic::Ordering::Release);
        self.inner.measuring(on);
    }

    fn idle(&self) {
        self.inner.idle();
    }

    fn follow_is_due(&self) -> bool {
        self.inner.follow_is_due()
    }

    fn open(&self, cx: DeviceContext<'_>) -> Result<Box<dyn DeviceModel>, ModelError> {
        let fails = cx.index == self.fault.device;
        let inner = self.inner.open(cx)?;
        if fails && self.fault.how == Failure::Open {
            // The part is built, and then something the runtime does after
            // it fails: its buffers are gone with this error.
            return Err(ModelError::Invalid("injected failure while opening the part".into()));
        }
        let watch = match self.fault.how {
            Failure::Sequence { token, after } if fails => Some(FaultWatch::new(token, after)),
            _ => None,
        };
        Ok(Box::new(FaultyPart {
            inner,
            fault: fails.then_some(self.fault),
            steps: 0,
            measuring: self.measuring.clone(),
            watch,
            faults: Vec::new(),
        }))
    }
}

struct FaultyPart {
    inner: Box<dyn DeviceModel>,
    fault: Option<Fault>,
    steps: u64,
    /// Whether the conductor's warm-up or measurement steps run, for [`Failure::Serving`].
    measuring: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// For [`Failure::Sequence`]: the sequences found wrong, and the faults of the step.
    watch: Option<FaultWatch>,
    faults: Vec<SequenceFault>,
}

impl DeviceModel for FaultyPart {
    fn logits_per_row(&self) -> u32 {
        self.inner.logits_per_row()
    }

    fn enqueue(&mut self, step: &StepContext<'_>) -> Result<Option<Logits>, ModelError> {
        self.steps += 1;
        if let Some(fault) = self.fault {
            match fault.how {
                Failure::Error if fault.step == self.steps => {
                    return Err(ModelError::Invalid(format!(
                        "injected failure in step {}",
                        self.steps
                    )));
                }
                Failure::Panic if fault.step == self.steps => {
                    panic!("injected panic in step {}", self.steps);
                }
                Failure::Serving if !self.measuring.load(std::sync::atomic::Ordering::Acquire) => {
                    return Err(ModelError::Invalid("injected failure while serving".into()));
                }
                _ => {}
            }
        }
        self.faults.clear();
        if let Some(watch) = &mut self.watch {
            watch.step(&step.record, &mut self.faults);
        }
        self.inner.enqueue(step)
    }

    fn wait(&mut self, end: &ares_cuda::Event) -> Result<(), ModelError> {
        self.inner.wait(end)
    }

    fn picked(&mut self, picks: &[Pick]) {
        self.inner.picked(picks);
    }

    fn paused(&self) -> bool {
        self.inner.paused()
    }

    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        self.inner.rows_not_exact(out);
    }

    fn sequence_faults(&mut self, out: &mut Vec<SequenceFault>) {
        self.inner.sequence_faults(out);
        out.append(&mut self.faults);
    }

    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.inner.model_draft_probs(out);
    }
    fn model_draft_tree(&mut self, out: &mut Vec<crate::DraftTreeNode>) {
        self.inner.model_draft_tree(out);
    }

    fn logit_tokens(&self) -> ares_cuda::DevicePtr {
        self.inner.logit_tokens()
    }

    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.inner.model_drafts()
    }

    fn model_draft_ms(&mut self) -> f64 {
        self.inner.model_draft_ms()
    }

    fn step_failed(&mut self, stream: &ares_cuda::Stream) {
        self.inner.step_failed(stream);
    }

    fn graph_counts(&self) -> GraphCounts {
        self.inner.graph_counts()
    }

    fn tower(&mut self, stream: &ares_cuda::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        self.inner.tower(stream, job)
    }

    fn transfer(
        &mut self,
        cx: &TransferContext<'_>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.inner.transfer(cx, item)
    }

    fn wait_sharing(
        &mut self,
        end: &ares_cuda::Event,
        share: &std::sync::atomic::AtomicU32,
    ) -> Result<(), ModelError> {
        self.inner.wait_sharing(end, share)
    }
}
