//! The sampler's step data: the parts of a pick and what the kernels run for them.

/// The most logits one device holds per row: the histograms' limbs are sized for it.
pub const SAMPLE_MAX_VOCAB: u32 = 1 << 18;

/// Which cut a level of the radix descent works on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Descent {
    /// The `k` most probable tokens, by count.
    TopK = 0,
    /// The most probable tokens that hold a share, by weight.
    TopP = 1,
    /// The radius of locally typical sampling, by weight.
    Typical = 2,
    /// The hundredth most probable token (mirostat 1), by count.
    K100 = 3,
}

/// What a pass over the row's tokens adds up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassMode {
    /// The sums of the set: count, weight, entropy term, deviation terms.
    Stats = 0,
    /// The tokens above XTC's threshold.
    Xtc = 1,
    /// The keys within the radius of typical sampling.
    Typical = 2,
    /// The keys below the hundredth (mirostat 1).
    Gather = 3,
    /// The sums of the set that is left, after the draw.
    Tail = 4,
    /// The sums of all tokens as the model gave their logits.
    Raw = 5,
}

/// What the kernel after a pass does with its totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    NSigma = 0,
    TypicalMean = 1,
    TypicalSet = 2,
    XtcTarget = 3,
    XtcCut = 4,
    Temperature = 5,
    Mirostat2 = 6,
    Mirostat1 = 7,
    Tail = 8,
    Raw = 9,
}

/// One part of the picks of a batch. The parts run in the order of
/// `SamplePlan::steps`; where a part ends with partial results that the
/// devices must add up, `SamplerKernels::enqueue` says how many values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleStep {
    /// The best tokens of this device's slice of the model's own logits (for
    /// the rows that report the model's probabilities).
    RawTop,
    /// The best tokens of all devices, the same (several devices only).
    RawJoin,
    /// A pass at `position`: this device's partial result.
    Pass(PassMode, u32),
    /// What a stage at `position` does with the totals of its pass.
    Stage(Phase, u32),
    /// The corrections of the rows: entries, then masks.
    Correct,
    /// The best tokens of this device's slice.
    Top,
    /// The best tokens of all devices (several devices only).
    Join,
    /// A level of a descent at `position`: this device's histogram.
    Level(Descent, u32, u32),
    /// The same level: one level down from the histogram of all devices.
    Decide(Descent, u32, u32),
    /// Mirostat 1 at `position`: the first hundred keys of this device.
    Gather(u32),
    /// Mirostat 1 at `position`: the `k` of the keys of all devices.
    Mirostat1(u32),
    /// The best score of this device's slice.
    Pick,
    /// The pick.
    Finish,
    /// The best tokens of the set the chain left (after the chain).
    PostTop,
    /// The same for all devices (several devices only).
    PostJoin,
    /// The logit of the pick, from the device that holds it.
    PickLogit,
    /// The probabilities and the surprise of the pick.
    Report,
}
