//! One skeleton of phases for both loads: what every load does, in this order, with a line in
//! the log as each phase begins and one as it ends with its time. A pipeline's load fills the
//! phases in ([`Pipeline`] and [`Placed`]): `dense.rs` and `qwen4exp.rs`.
//!
//! 1. **plan**: the model's line, and what was asked, read and checked before a device is
//!    touched;
//! 2. **devices**: the devices held, then on them the split, the context and the placement, the
//!    plan in the log, and the model built for it;
//! 3. **budget**: the host RAM the engine may use, and what the runtime starts with;
//! 4. **start**: the weights to the devices and the engine started (`start.rs`), with the
//!    runtime's own warm-up: its first steps, and for a dense model the price of a step;
//! 5. **warm-up**: a mixture's tiers of experts filled before the first request (`qwen4exp/
//!    tiers.rs`); a dense model has no such phase;
//! 6. **prices**: the price of a step, measured once the model serves as it will (a mixture's,
//!    after its warm-up); a dense model's was measured in its start, and its line follows there;
//! 7. **log**: what each device took, and where the context lies.

use std::sync::Arc;
use std::time::Instant;

use ares_gpu::GpuDevice;
use ares_model::qwen4exp::device::MixtureGpu;
use ares_runtime::{Backend, Model, Runtime};

use super::devices::{Devices, Held};
use super::ram::Budget;
use super::start::{self, Engine};
use super::{LoadError, Loaded};
use crate::models::Site;
use crate::plan::LoadOptions;

/// A phase of a load, in the order of [`run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Plan,
    Devices,
    Budget,
    Start,
    WarmUp,
    Prices,
    Log,
}

impl Phase {
    /// The phase's name in the log.
    pub(super) fn name(self) -> &'static str {
        match self {
            Phase::Plan => "plan",
            Phase::Devices => "devices",
            Phase::Budget => "budget",
            Phase::Start => "start",
            Phase::WarmUp => "warm-up",
            Phase::Prices => "prices",
            Phase::Log => "log",
        }
    }

    /// The phase a client sees of the load (`progress::Load::phase`, #312): `planning` up to
    /// the engine's start, `uploading` while the weights go to the devices and the engine takes
    /// its first steps, `warming up` while a mixture's tiers fill, `measuring` while the price
    /// of a step is measured. `None` keeps the one before: the last lines of the log. The
    /// account only moves forward, so the loads a trial of drafters runs one after another do
    /// not take it back to `planning`.
    pub(super) fn shown(self) -> Option<&'static str> {
        match self {
            Phase::Plan | Phase::Devices | Phase::Budget => Some("planning"),
            Phase::Start => Some("uploading"),
            Phase::WarmUp => Some("warming up"),
            Phase::Prices => Some("measuring"),
            Phase::Log => None,
        }
    }

    /// What the phase does, for its first line.
    fn what(self) -> &'static str {
        match self {
            Phase::Plan => "what was asked, checked before a device is touched",
            Phase::Devices => {
                "the devices held; the split, the context and the placement on them; the model built"
            }
            Phase::Budget => "the host RAM the engine may use",
            Phase::Start => "the weights to the devices, the engine started",
            Phase::WarmUp => "the tiers of experts filled before the first request",
            Phase::Prices => "the price of a step, measured as the model serves",
            Phase::Log => "what each device took",
        }
    }

    /// What whoever waits for the load reads of it; `None`: the phase takes no time.
    fn waited_for(self) -> Option<&'static str> {
        match self {
            Phase::Plan | Phase::Devices => Some("looking at the model and the devices"),
            Phase::Start => Some("reading the weights"),
            Phase::WarmUp => Some("filling the memory with the experts used most"),
            Phase::Prices => Some("measuring how long a step takes"),
            Phase::Budget | Phase::Log => None,
        }
    }
}

/// The phase a load is in, and since when: a line as a phase begins, and one as it ends with
/// its time. A phase that fails has no end line: the load's error follows.
#[derive(Default)]
struct Phases {
    current: Option<(Phase, Instant)>,
    /// The driver compiles the kernels when they are first used, and keeps them for later starts
    /// (Vulkan).
    compiles: bool,
}

impl Phases {
    /// Ends the phase under way and begins `phase`.
    fn begin(&mut self, phase: Phase) {
        self.end();
        if let Some(shown) = phase.shown() {
            crate::progress::phase(shown);
        }
        match phase.waited_for() {
            Some(what) if phase == Phase::Start && self.compiles => crate::progress::doing(
                format!("{what}, and the driver compiles the kernels, which takes long only once"),
            ),
            Some(what) => crate::progress::doing(what),
            None => {}
        }
        tracing::info!(
            event = "load_phase",
            phase = phase.name(),
            "load phase {}: {}",
            phase.name(),
            phase.what()
        );
        self.current = Some((phase, Instant::now()));
    }

    /// Ends the phase under way.
    fn end(&mut self) {
        let Some((phase, since)) = self.current.take() else { return };
        let took = since.elapsed();
        tracing::info!(
            event = "load_phase_done",
            phase = phase.name(),
            ms = u64::try_from(took.as_millis()).unwrap_or(u64::MAX),
            "load phase {}: done in {:.1} s",
            phase.name(),
            took.as_secs_f64()
        );
    }
}

/// A pipeline's load before its model is built: the phases up to its devices.
pub(super) trait Pipeline: Sized {
    /// What the plan read, for the devices phase.
    type Plan;

    /// The plan: the model's line, and what was asked, read and checked before a device is
    /// touched.
    fn plan(&mut self) -> Result<Self::Plan, LoadError>;

    /// The devices the load may use, held: the first part of the devices phase.
    fn hold_devices(&mut self, plan: &Self::Plan) -> Result<Vec<Held>, LoadError>;

    /// The rest of the devices phase, on `devices` (those of `held`, of one backend, in its
    /// order): the split, the context and the placement on them, the plan in the log, and
    /// the model built for it.
    fn place<D: GpuDevice>(
        self,
        plan: Self::Plan,
        held: Vec<Held>,
        devices: Vec<D>,
    ) -> Result<Built<impl Placed, D>, LoadError>
    where
        D::Gpu: MixtureGpu + Backend;
}

/// A model built for its devices, and what the load starts it with.
pub(super) struct Built<P: Placed, D> {
    /// The load's phases from here.
    pub(super) load: P,
    pub(super) model: Arc<P::Model>,
    /// The chat template in effect.
    pub(super) template: Option<String>,
    /// The devices it runs on, in the order of its parts.
    pub(super) devices: Vec<D>,
}

/// A pipeline's load once its model is built: the phases from the budget on.
pub(super) trait Placed {
    /// The model the pipeline built.
    type Model: Model + 'static;

    /// Whether the pipeline fills a tier of the model before the first request: the warm-up
    /// phase ([`Placed::warm_up`]).
    const WARMS_UP: bool = false;

    /// The budget phase: the host RAM the engine may use, and what the runtime starts with.
    fn budget(&mut self, model: &Arc<Self::Model>) -> Result<(Budget, Engine), LoadError>;

    /// What the start phase says of the model once the engine has started, before the prompt
    /// cache's line.
    fn started(&mut self, _model: &Arc<Self::Model>) {}

    /// The warm-up phase.
    fn warm_up(&mut self, _runtime: &Runtime, _model: &Arc<Self::Model>) -> Result<(), LoadError> {
        Ok(())
    }

    /// Whether the load is cut short (the server stops): the price of a step is not measured.
    fn stopped(&self) -> bool {
        false
    }

    /// The prices phase, for an engine that measures the price of a step after its start
    /// ([`Engine::prices_later`]).
    fn prices(&mut self, runtime: &Runtime, _model: &Arc<Self::Model>) -> Result<(), LoadError> {
        runtime
            .measure_prices()
            .map_err(|e| LoadError::Start(format!("measuring the price of a step: {e}")))
    }

    /// The log phase: what each device took and where the context lies; the load's end.
    fn log(
        self,
        runtime: Runtime,
        model: &Arc<Self::Model>,
        budget: &Budget,
    ) -> Result<Loaded, LoadError>;
}

/// Runs `pipeline`'s load of the model of `options` at `site` through the phases, begun at
/// `begun`.
pub(super) fn run<P: Pipeline>(
    mut pipeline: P,
    options: &LoadOptions,
    site: &Site,
    begun: Instant,
) -> Result<Loaded, LoadError> {
    let mut phases = Phases::default();
    phases.begin(Phase::Plan);
    let plan = pipeline.plan()?;
    phases.begin(Phase::Devices);
    let held = pipeline.hold_devices(&plan)?;
    match Devices::of(&held) {
        Devices::Cuda(devices) => {
            serve(pipeline.place(plan, held, devices)?, phases, options, site, begun)
        }
        Devices::Vulkan(devices) => {
            phases.compiles = true;
            serve(pipeline.place(plan, held, devices)?, phases, options, site, begun)
        }
    }
}

/// The phases of [`run`] from the budget on, for the model `built`.
fn serve<P: Placed, D: GpuDevice>(
    built: Built<P, D>,
    mut phases: Phases,
    options: &LoadOptions,
    site: &Site,
    begun: Instant,
) -> Result<Loaded, LoadError>
where
    D::Gpu: Backend,
{
    let Built { mut load, model, template, devices } = built;
    phases.begin(Phase::Budget);
    let (budget, engine) = load.budget(&model)?;
    phases.begin(Phase::Start);
    let prices_later = engine.prices_later;
    let runtime = start::start(&model, devices, options, site, &budget, engine, template, begun)?;
    load.started(&model);
    start::log_ssd(&runtime, budget.ssd.as_ref());
    if P::WARMS_UP {
        phases.begin(Phase::WarmUp);
        load.warm_up(&runtime, &model)?;
    }
    if prices_later {
        // The price of a step is measured on the tiers the warm-up left: measured before it,
        // a step of a few rows waited for the drive and every window looked dear (one row 22.9
        // ms, two rows 118.7 on two cards, 2026-11-25; #70). A server that stops measures
        // nothing more.
        phases.begin(Phase::Prices);
        if !load.stopped() {
            load.prices(&runtime, &model)?;
        }
    }
    start::log_prices(&runtime, &model.drafters());
    phases.begin(Phase::Log);
    let loaded = load.log(runtime, &model, &budget)?;
    phases.end();
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    /// The lines a test's subscriber writes.
    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl tracing_subscriber::fmt::MakeWriter<'_> for Lines {
        type Writer = Lines;

        fn make_writer(&self) -> Lines {
            self.clone()
        }
    }

    #[test]
    fn a_phase_has_a_line_as_it_begins_and_one_as_it_ends_and_the_next_begins_after() {
        let lines = Lines::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(lines.clone())
            .with_ansi(false)
            .without_time()
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let mut phases = Phases::default();
            phases.begin(Phase::Plan);
            phases.begin(Phase::Devices);
            phases.end();
            // A load ends its last phase once.
            phases.end();
        });
        let text = String::from_utf8(lines.0.lock().unwrap().clone()).unwrap();
        let said: Vec<&str> = text
            .lines()
            .filter_map(|line| line.split_once("load phase ").map(|(_, s)| s))
            .collect();
        assert_eq!(said.len(), 4, "{text}");
        assert!(said[0].starts_with("plan: what was asked, checked before a device is touched"));
        assert!(said[1].starts_with("plan: done in "), "{}", said[1]);
        assert!(said[2].starts_with("devices: the devices held"), "{}", said[2]);
        assert!(said[3].starts_with("devices: done in "), "{}", said[3]);
        assert!(text.contains("event=\"load_phase_done\" phase=\"devices\" ms="), "{text}");
    }

    /// A client of `/v1/models` sees the phase of a load (#312): planning up to the engine's
    /// start, then uploading, warming up and measuring; the log's last phase keeps the one
    /// before.
    #[test]
    fn a_client_sees_each_phase_of_the_load() {
        let model = "a-model-whose-phases-are-seen";
        crate::progress::begin(model);
        let seen = || crate::progress::of(model).unwrap().phase;
        assert_eq!(seen(), "planning");
        let mut phases = Phases::default();
        for (phase, shown) in [
            (Phase::Plan, "planning"),
            (Phase::Devices, "planning"),
            (Phase::Budget, "planning"),
            (Phase::Start, "uploading"),
            (Phase::WarmUp, "warming up"),
            (Phase::Prices, "measuring"),
            (Phase::Log, "measuring"),
        ] {
            phases.begin(phase);
            assert_eq!(seen(), shown, "{phase:?}");
        }
        // A trial of drafters loads the model again in the same account: the phase a client
        // sees does not go back.
        let mut again = Phases::default();
        again.begin(Phase::Plan);
        again.begin(Phase::Start);
        assert_eq!(seen(), "measuring");
        phases.end();
        again.end();
        crate::progress::finish();
        assert_eq!(crate::progress::of(model), None);
    }
}
