//! The choices a model is opened with: what the server sets for the model it
//! serves, and what the tests and tools set for the models they open.

use std::sync::OnceLock;
use std::time::Duration;

use ares_runtime::expert_store::Serve;

use super::part::Options;

/// How a model is spread over its devices.
#[derive(Clone, Debug, PartialEq)]
pub enum Spread {
    /// Two devices on every layer when they can (each able to write the other's memory, mixers
    /// the fused read takes) and no layer bounds are given; otherwise, and for more than two
    /// devices, by layers. ([`Spread::Tensor`] puts devices without peer access on every layer
    /// too, through host memory; [`Spread::Trial`] times every layer against the split by
    /// layers.)
    Auto,
    /// Every device on every layer or a range of layers each, as a trial at load finds faster
    /// (`roles.rs`): the workers' roles as for a [`Spread::Tensor`] that gives neither the share
    /// nor the shared expert, and the split by layers timed beside them, on any route. By
    /// layers where the devices cannot share every layer (one device, layer bounds, a backend
    /// without the exchange, mixers the fused read does not take). Asked only, not
    /// [`Spread::Auto`]: the trial's step on every layer runs faster than a session's (on two
    /// cards 40 % below it, by layers 12 %), so it favours every layer, and more than two cards
    /// on every layer have not run (docs/dev/experiments/two-cards.md).
    Trial,
    /// A range of layers per device: one sequence uses one device at a time.
    Layers,
    /// Every device on every layer. What is `None` is taken from a measurement at load: the
    /// mixer is the device whose read of a stream mixer is fastest, the workers' shares of
    /// the recurrent heads the mixer leaves follow their read speeds. With neither the share
    /// nor the shared expert given, a trial at load times the workers computing a share of
    /// the recurrent heads and the shared expert (the mixer's share its read speed's share of
    /// all) against the workers holding experts only (share 1, the shared expert on the
    /// mixer), and keeps the faster (`roles.rs`). With one of them given, the share is that
    /// of the read speeds and the shared expert the first worker's, unless said otherwise.
    Tensor {
        /// The device that holds the streams and runs the mixers.
        mixer: Option<usize>,
        /// Its share of the key heads of the recurrent layers.
        core_share: Option<f64>,
        /// Whether it computes the shared expert.
        shared_on_mixer: Option<bool>,
        /// The workers' shares of the key heads the mixer leaves, in the order of the
        /// workers (every device but the mixer, in the order of the devices), summing to 1.
        worker_shares: Option<Vec<f64>>,
    },
}

/// How a test holds the thread of a worker back in a pass (a prompt read layer by layer by
/// both devices on every layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerLag {
    /// It asks for the picks of a layer only when the mixer's thread has enqueued the next
    /// layer's copies, at every layer but the last. The mixer's thread gets there without it
    /// in a pass of up to four micro-batches (its ring of inboxes); in a longer one it waits
    /// for the device, so the pass stands still.
    Overtaken,
    /// It stands still from this layer on.
    Stuck(usize),
    /// In the first layer it stands still for so long in every micro-batch, between its wait for the
    /// experts' input and the kernel that reads it: time for the mixer to send the next one's.
    Input(Duration),
    /// By layers, on the last part: after the first micro-batch of its first group, it
    /// stands still until the engine has been asked something and the device before has
    /// filled the link with the next group's parcels; then it goes on to pause, with those
    /// parcels still in the link. For the test of a pause that drains them.
    LayersAwaitAsk,
    /// On the first part, after the first micro-batch of a pass's first group at its first
    /// layer, it stands still until the engine has been asked something, then goes on to
    /// pause there. Only a pass of more than one micro-batch, which can pause between
    /// pieces; a pass of the own rows that only copies the far slots runs free. For a test
    /// that needs a request to cut into the pass whatever the load.
    AwaitAsk,
    /// Once, where the worker has seen that the mixer has not let the first piece of a pass run,
    /// it stands still until the pass has paused. The mixer lets that piece run only then, and
    /// after it stands still as with [`WorkerLag::AwaitAsk`]: it pauses before the second piece.
    BetweenLooks,
    /// As [`WorkerLag::AwaitAsk`], and the copy of the first micro-batch's mixed input to the host waits
    /// on its stream behind other copies, as it does behind the experts that are uploaded.
    Copies,
}

/// Whether a device's decode kernels read the experts of the RAM tier where they lie, over the
/// link (#219, `expert_store/far.rs` of `ares-runtime`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InRam {
    /// Where the device reads an expert in place no slower than an upload or the CPU's job
    /// would serve it, by a measurement at load: what the engine runs.
    Measured,
    /// Always, or never: for the tests and measurements of either way.
    Always,
    Never,
}

static INSISTED: OnceLock<InRam> = OnceLock::new();

/// Takes `way` wherever a model of this process would measure ([`InRam::Measured`]) on a device
/// that can read experts in RAM: a test switch of the server (`ARES_TEST_READ_IN_RAM`), so that a
/// tester can compare the two ways on one build.
pub fn insist_on_in_ram(way: InRam) {
    let _ = INSISTED.set(way);
}

impl InRam {
    /// What is done where this was asked for, on a backend that `reads` experts in RAM or not.
    pub(super) fn insisted(self, reads: bool) -> InRam {
        match INSISTED.get() {
            Some(way) if reads && self == InRam::Measured => *way,
            _ => self,
        }
    }
}

/// How a prompt read layer by layer on a split by layers goes from one device to the next
/// (`runtime/hand_over.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandOver {
    /// Chosen for each pass by what it costs on this machine: what the parts' layers take, and
    /// what they waited for their experts in the last pass read whole and in the last pass in
    /// groups (each group brings them again). What the engine runs.
    #[default]
    Measured,
    /// Always group by group, or always whole: for the tests and measurements of either way.
    Groups,
    Whole,
}

/// The choices of a model on its devices.
#[derive(Clone, Debug)]
pub struct ModelOptions {
    /// The choices of every part.
    pub part: Options,
    /// Bytes of every device that stay free.
    pub headroom: u64,
    /// How the devices share the model.
    pub spread: Spread,
    /// The first layer of every device and the number of layers, to place the layers by hand
    /// or as an earlier placement of the load measured them ([`Placement::layers`]); `None`
    /// times a few splits on two or more devices (`roles.rs`) and keeps the fastest that
    /// fits, or [`Placement::plan`]'s.
    ///
    /// [`Placement::plan`]: super::Placement::plan
    /// [`Placement::layers`]: super::Placement::layers
    pub bounds: Option<Vec<usize>>,
    /// Free slots the store keeps per layer in VRAM; `None` for its default.
    pub reserve: Option<usize>,
    /// The most bytes of expert slots on a device, whatever it has left;
    /// `None` for all it has left.
    pub slot_bytes: Option<u64>,
    /// How an expert that is in no slot is served: the engine lets the
    /// store's measured costs decide between an upload and the CPU.
    pub serve: Serve,
    /// Whether the decode kernels read the misses that the RAM tier holds where they lie,
    /// instead of [`ModelOptions::serve`]'s way, per device.
    pub in_ram: InRam,
    /// Workers that compute experts on the CPU; `None` takes the cores the
    /// system reports, less one for each thread that drives the step.
    pub cpu_workers: Option<usize>,
    /// Bytes of the cache of n-gram table rows.
    pub row_cache: usize,
    /// How long a step may stand still before it is given up with an error
    /// that says what it waited for: a device that waits for an expert
    /// nobody brings would otherwise wait for ever.
    pub stall: Duration,
    /// Transit slots of every device for the experts a wide step misses, to
    /// measure what they are worth; `None` lets the plan of the store decide
    /// (`plan_transit`), 0 brings the misses into the tier's slots.
    pub transit: Option<u32>,
    /// Whether wide steps start the reads of the layers ahead on a guess: what the wide step
    /// before missed there and no tier holds. Off unless a measurement asks for it: that
    /// guess is mostly wrong (what a step read and the heat keeps is in RAM afterwards, so
    /// what is left to guess is what one row used), and with it a prompt read 1.6 to 2.8 GiB
    /// more from the file and 5 to 30 % slower (measured 2026-11-12, see
    /// `docs/dev/experiments/flash-next-prompts.md`).
    pub read_ahead: bool,
    /// The bytes of a piece of the RAM tier under the runtime: what the tier
    /// locks or gives back at a time. `None` for the store's own size; tests
    /// of a small model name a smaller one.
    pub ram_piece: Option<usize>,
    /// The most rows of a prompt read layer by layer through the runtime: a step of one
    /// prompt wider than the parts' own scratch ([`Options::own_rows`]) runs as a pass, every
    /// row through a layer before the next layer, each expert brought once for the step, its
    /// rows kept on VRAM the expert slots lend (as many as they can lend for: the model's
    /// `max_rows` says). 0: none; a prompt read alone takes lent steps of up to
    /// [`Options::max_rows`] rows.
    pub pass_rows: u32,
    /// Where the trial of the workers' roles (and under [`Spread::Trial`] of every layer
    /// against by layers) and the trial of the bounds of a split by layers are kept between
    /// loads, per model, cards, driver and binary (`roles.rs`); `None` measures them at every
    /// placement that does not pin them.
    pub roles_dir: Option<std::path::PathBuf>,
    /// How a pass read by layers is handed from one device to the next.
    pub hand_over: HandOver,
    /// The copies of the model's files on other drives: what is read while the model runs (its
    /// experts and the rows of its n-gram table) comes from all of them. The file of an MTP
    /// block has none.
    pub copies: ares_io::ModelCopies,
    /// For tests: the worker's thread comes late to the layers of a pass.
    pub worker_lag: Option<WorkerLag>,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            part: Options::default(),
            headroom: 256 << 20,
            spread: Spread::Auto,
            bounds: None,
            reserve: None,
            slot_bytes: None,
            serve: Serve::Measured,
            in_ram: InRam::Measured,
            cpu_workers: None,
            row_cache: 16 << 20,
            stall: Duration::from_secs(30),
            transit: None,
            read_ahead: false,
            ram_piece: None,
            pass_rows: 0,
            roles_dir: None,
            hand_over: HandOver::Measured,
            copies: ares_io::ModelCopies::default(),
            worker_lag: None,
        }
    }
}
