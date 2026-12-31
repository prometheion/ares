//! The plan of a sampler's batch and one device's view of its rows.

use ares_core::DevicePtr;
use ares_core::sampler::{Descent, PassMode, Phase, SampleStep};

use crate::{MAX_STAGES, SampleRow, Stage};

/// What the rows of a batch need, which decides the kernels that run: a batch
/// of greedy rows takes two launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplePlan {
    /// Some row is drawn and not the most probable token.
    sampled: bool,
    /// Some row has entries or a mask.
    entries: bool,
    mask: bool,
    /// Some row reports the model's own probabilities / those after the chain.
    raw: bool,
    post: bool,
    /// Some row reports a surprise.
    surprise: bool,
    /// For each position of the programs, a bit for every stage some row has
    /// there (bit `n` for the stage with code `n`, bit 10 for a dynamic
    /// temperature).
    stages: [u16; MAX_STAGES],
}

const DYNAMIC: u16 = 1 << 10;

fn bit(stage: Stage) -> u16 {
    1 << (stage as u16)
}

impl SamplePlan {
    /// The plan of a batch with these rows.
    pub fn of<'a>(rows: impl IntoIterator<Item = &'a SampleRow>) -> Self {
        let mut plan = Self::default();
        for row in rows {
            plan.sampled |= row.sampled();
            plan.entries |= row.entries().1 > 0;
            plan.mask |= row.mask().is_some();
            if let Some((after_chain, _)) = row.logprobs() {
                plan.raw |= !after_chain;
                plan.post |= after_chain;
            }
            plan.surprise |= row.mirostat();
            if row.sampled() {
                for (i, stage) in row.program().into_iter().enumerate() {
                    plan.stages[i] |= bit(stage);
                    if stage == Stage::Temperature && row.dynamic_temperature() {
                        plan.stages[i] |= DYNAMIC;
                    }
                }
            }
        }
        plan
    }

    /// Whether any row reports probabilities, which come back in a record of
    /// their own.
    pub fn logprobs(&self) -> bool {
        self.raw || self.post
    }

    /// Whether any row reports a probability or a surprise after its pick.
    fn reports(&self) -> bool {
        self.raw || self.post || self.surprise
    }

    /// The parts of the picks, in order, for `devices` devices.
    pub fn steps(&self, devices: u32) -> Vec<SampleStep> {
        let several = devices > 1;
        let mut steps = Vec::new();
        if self.raw {
            steps.push(SampleStep::RawTop);
            if several {
                steps.push(SampleStep::RawJoin);
            }
            steps.push(SampleStep::Pass(PassMode::Raw, 0));
            steps.push(SampleStep::Stage(Phase::Raw, 0));
        }
        if self.entries || self.mask {
            steps.push(SampleStep::Correct);
        }
        steps.push(SampleStep::Top);
        if several {
            steps.push(SampleStep::Join);
        }
        if self.sampled {
            for (position, kinds) in self.stages.iter().enumerate() {
                let position = position as u32;
                let has = |stage: Stage| kinds & bit(stage) != 0;
                if has(Stage::Mirostat1) {
                    self.levels(&mut steps, Descent::K100, position);
                    steps.push(SampleStep::Gather(position));
                    steps.push(SampleStep::Mirostat1(position));
                }
                if has(Stage::TopK) || has(Stage::Mirostat1) {
                    self.levels(&mut steps, Descent::TopK, position);
                }
                if has(Stage::TopNSigma) {
                    steps.push(SampleStep::Pass(PassMode::Stats, position));
                    steps.push(SampleStep::Stage(Phase::NSigma, position));
                }
                if has(Stage::Typical) {
                    steps.push(SampleStep::Pass(PassMode::Stats, position));
                    steps.push(SampleStep::Stage(Phase::TypicalMean, position));
                    self.levels(&mut steps, Descent::Typical, position);
                    steps.push(SampleStep::Pass(PassMode::Typical, position));
                    steps.push(SampleStep::Stage(Phase::TypicalSet, position));
                }
                if has(Stage::TopP) {
                    self.levels(&mut steps, Descent::TopP, position);
                }
                if has(Stage::Xtc) {
                    steps.push(SampleStep::Pass(PassMode::Stats, position));
                    steps.push(SampleStep::Stage(Phase::XtcTarget, position));
                    steps.push(SampleStep::Pass(PassMode::Xtc, position));
                    steps.push(SampleStep::Stage(Phase::XtcCut, position));
                }
                if has(Stage::Temperature) && kinds & DYNAMIC != 0 {
                    steps.push(SampleStep::Pass(PassMode::Stats, position));
                    steps.push(SampleStep::Stage(Phase::Temperature, position));
                }
                if has(Stage::Mirostat2) {
                    steps.push(SampleStep::Pass(PassMode::Stats, position));
                    steps.push(SampleStep::Stage(Phase::Mirostat2, position));
                }
            }
            steps.push(SampleStep::Pick);
            steps.push(SampleStep::Finish);
        }
        if self.post || self.surprise {
            steps.push(SampleStep::Pass(PassMode::Tail, 0));
            steps.push(SampleStep::Stage(Phase::Tail, 0));
        }
        if self.post {
            steps.push(SampleStep::PostTop);
            if several {
                steps.push(SampleStep::PostJoin);
            }
        }
        if self.reports() {
            steps.push(SampleStep::PickLogit);
            steps.push(SampleStep::Report);
        }
        steps
    }

    fn levels(&self, steps: &mut Vec<SampleStep>, descent: Descent, position: u32) {
        for level in 0..3 {
            steps.push(SampleStep::Level(descent, position, level));
            steps.push(SampleStep::Decide(descent, position, level));
        }
    }
}

/// One device's view of the rows to pick.
#[derive(Clone, Copy, Debug)]
pub struct SampleBatch {
    /// Row `r` has its logits at `logits + r * stride * 4`, `n_local` f32.
    /// Rows that have corrections are changed in place.
    pub logits: DevicePtr,
    pub stride: u32,
    pub n_rows: u32,
    /// The rows the scratch area and the exchange buffer were sized for. The
    /// place of a row's scratch follows from this and not from `n_rows`, so
    /// that batches of different sizes use the same memory the same way.
    pub capacity: u32,
    /// The logits this device holds per row, at most [`ares_core::sampler::SAMPLE_MAX_VOCAB`].
    pub n_local: u32,
    /// Column `i` is token `tokens[first + i]` (u32), or `first + i` when
    /// this is null.
    pub tokens: DevicePtr,
    pub first: u32,
    /// For the columns of a token list: column of every token of the
    /// vocabulary (u32, `u32::MAX` where this device holds none), see
    /// `SamplerKernels::invert`. Null without a token list.
    pub inverse: DevicePtr,
    /// The number of tokens of the vocabulary.
    pub vocab: u32,
    /// [`SampleRow::BYTES`] bytes per row.
    pub params: DevicePtr,
    /// The corrections of the rows (16 bytes each, `Entry`); the rows name
    /// theirs. Null when no row has any.
    pub entries: DevicePtr,
    /// The masks of the rows: [`SampleBatch::mask_words`] u32 each, a bit
    /// per token. Null when no row has one.
    pub masks: DevicePtr,
    pub mask_words: u32,
    /// [`crate::SamplePick::BYTES`] bytes per row,
    /// written by the kernels.
    pub out: DevicePtr,
    /// [`crate::LogprobOut::BYTES`] bytes per row,
    /// written for the rows that report probabilities. Null when none does.
    pub logprobs: DevicePtr,
    /// `SamplerKernels::scratch_bytes(capacity)` bytes that the caller
    /// cleared once (`SamplerKernels::clear`) and that nothing else writes.
    pub scratch: DevicePtr,
    /// `SamplerKernels::exchange_values(capacity, devices)` f32 values:
    /// what the devices add up between the parts.
    pub exchange: DevicePtr,
    /// The devices that share the vocabulary, and which of them this is.
    pub devices: u32,
    pub rank: u32,
}
