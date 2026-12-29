//! The start phase both loads share ([`super::phases`]): from a model built
//! for its devices and the host RAM it may use to a running engine, with the
//! plan's line of the RAM, the runtime's settings, the start, and what the
//! engine found when it started; and the line of the price of a step.

use std::sync::Arc;
use std::time::Instant;

use ares_core::units::Bytes;
use ares_gpu::{Gpu, GpuDevice};
use ares_runtime::{Backend, GpuConfig, Model, Runtime, RuntimeConfig, SsdConfig};

use super::ram::{self, Budget, Rest};
use super::{LoadError, VRAM_HEADROOM, join, short};
use crate::models::Site;
use crate::plan::{CELLS_PER_PAGE, LoadOptions};

/// What a loader decided that the runtime starts with.
pub(crate) struct Engine {
    /// The pages of the pool of sequence state.
    pub pages: u32,
    /// The sequences that run at once.
    pub parallel: u32,
    /// The most rows of a sequence's window: 1 when the model does not draft.
    pub window: u32,
    /// The most rows of a step; 0 for the model's own.
    pub max_rows: u32,
    /// The rows a prompt read alone takes a step whatever it costs
    /// ([`RuntimeConfig::lone_rows`]); 0 for all.
    pub lone_rows: u32,
    /// The tokens of context, for the advice when an estimate was too low.
    pub context: u32,
    /// The loader measures the price of a step itself once the model serves
    /// as it will ([`ares_runtime::Runtime::measure_prices`], [`log_prices`]):
    /// the warm-up leaves it out.
    pub prices_later: bool,
}

/// Starts the runtime over `model` on `devices` with `budget`: logs the
/// plan's line of the RAM, loads the weights and starts the engine, and
/// gives it `template` (the chat template in effect). A failure that is a
/// lack of memory says the way around it, and is no room next to other
/// models at `site`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn start<M: Model + 'static, D: GpuDevice>(
    model: &Arc<M>,
    devices: Vec<D>,
    options: &LoadOptions,
    site: &Site,
    budget: &Budget,
    engine: Engine,
    template: Option<String>,
    begun: Instant,
) -> Result<Runtime, LoadError>
where
    D::Gpu: Backend,
{
    if template.is_none() {
        tracing::warn!(
            "the model file has no chat template: /v1/chat/completions will refuse requests, \
             /v1/completions works"
        );
    }
    budget.log();
    let runtime_config = RuntimeConfig {
        pages: engine.pages,
        cells_per_page: CELLS_PER_PAGE,
        max_slots: engine.parallel,
        queue: options.queue,
        window_rows: engine.window,
        cache_ram: budget.cache_ram(),
        ssd: budget.ssd.clone(),
        max_rows: engine.max_rows,
        lone_rows: engine.lone_rows,
        warm_up_prices: !engine.prices_later,
        longest_step: devices.iter().any(shares_the_ram::<D::Gpu>).then_some(LONGEST_STEP),
        max_request_context: options.max_request_context,
        generation_floor: options
            .generation_floor
            .unwrap_or(RuntimeConfig::default().generation_floor),
        watchdog: match options.watchdog {
            None => RuntimeConfig::default().watchdog,
            Some(0) => None,
            Some(seconds) => Some(std::time::Duration::from_secs(seconds)),
        },
        ..RuntimeConfig::default()
    };
    let gpu = GpuConfig {
        vram_headroom: VRAM_HEADROOM,
        ram_limit: budget.lockable(),
        ram_shared: site.shared.is_some(),
        ram_visible: budget.visible(),
        profile: options.step_profile.map(|steps| ares_runtime::ProfileLog {
            steps,
            top: 8,
            log: std::sync::Arc::new(|line| tracing::info!("{line}")),
        }),
        ..GpuConfig::new(&runtime_config, &**model)
    };
    tracing::info!("loading the weights");
    let loading = Instant::now();
    let machine = Some(ram::machine());
    let started =
        Runtime::start_gpu_following(model.clone(), devices, runtime_config, gpu, machine);
    let runtime = started.map_err(|e| {
        let error = e.to_string();
        let short_of_memory = e.is_no_room();
        // The RAM tier's own refusal (not the VRAM budget's, whose words
        // contain these).
        let error = LoadError::Start(
            if budget.rest() == Rest::Experts && error.contains("the RAM budget") {
                format!(
                    "{error}. The tier of experts is what --ram leaves after the {} the engine \
                     needs for its buffers: name a larger --ram",
                    Bytes(budget.required)
                )
            } else if options.context.is_none() && short_of_memory {
                // A context that was estimated to fit and did not is the
                // server's mistake, and the operator should know the way
                // around it.
                format!(
                    "{error}. The context of {} tokens was chosen from an estimate of what the \
                     model takes; name a smaller one with --context",
                    engine.context
                )
            } else {
                error
            },
        );
        // The estimate was too low: next to other models that is no room.
        if short_of_memory { short(site, error) } else { error }
    })?;
    let runtime = runtime.with_chat_template(template);
    tracing::info!(
        event = "model_loaded",
        load_ms = u64::try_from(loading.elapsed().as_millis()).unwrap_or(u64::MAX),
        since_start_ms = u64::try_from(begun.elapsed().as_millis()).unwrap_or(u64::MAX),
        "weights on the devices and the engine started in {:.1} s ({:.1} s since the start); the \
         model takes requests once its load is done",
        loading.elapsed().as_secs_f64(),
        begun.elapsed().as_secs_f64()
    );
    Ok(runtime)
}

/// What an engine found when it started: whether the prompt cache on SSD
/// (`ssd`, when one was asked for) is in use and what its store holds.
pub(crate) fn log_ssd(runtime: &Runtime, ssd: Option<&SsdConfig>) {
    let (Some(snapshot), Some(ssd)) = (runtime.snapshot(), ssd) else { return };
    let held = snapshot.counters.ssd;
    match &snapshot.ssd_problem {
        Some(why) => tracing::warn!(
            "the prompt cache on SSD in {} is not in use, the cache lives in the devices and \
             in RAM alone: {why}",
            ssd.dir.display()
        ),
        None => {
            crate::progress::fact(
                "Cache",
                format_args!(
                    "{} holds {} of prompts, at most {}",
                    ssd.dir.display(),
                    Bytes(held.store_bytes),
                    Bytes(ssd.max_bytes)
                ),
            );
            tracing::info!(
                "prompt cache on SSD: {}, at most {} for everything in it{}; this model's store \
             holds {} pages and {} checkpoints in {}; texts of {} tokens and more are \
             written when they leave RAM, and when the model is unloaded",
                ssd.dir.display(),
                Bytes(ssd.max_bytes),
                ssd.write_budget.map_or(String::new(), |day| format!(
                    ", and it writes at most {} a day",
                    Bytes(day)
                )),
                held.store_pages,
                held.store_states,
                Bytes(held.store_bytes),
                ssd.min_cells
            );
        }
    }
}

/// The price of a step as it was measured, by rows and for each of the
/// model's `drafters` by drafts, with the sizes whose price was held to that
/// of a step of more rows; nothing before it was measured.
pub(crate) fn log_prices(runtime: &Runtime, drafters: &[ares_runtime::Drafter]) {
    let Some(calibration) = runtime.snapshot().and_then(|snapshot| snapshot.calibration) else {
        return;
    };
    let table =
        |points: &[(u32, f64)]| join(points.iter().map(|(n, ms)| format!("{n}: {ms:.1}")), ", ");
    let held = match calibration.held.is_empty() {
        true => String::new(),
        false => format!(
            "; held to the price of a step of more rows, which measured less (what the smaller \
             ones waited for, such as an expert from the drive, is not their work), measured: {}",
            table(&calibration.held)
        ),
    };
    if let Some(rows) = calibration.bounded {
        tracing::info!(
            "prompts are read in steps of at most {rows} rows: one of the usual size would take \
             more than {} s on this device, which holds every other request and nears the time \
             after which a driver ends its work (i915: 20 s)",
            LONGEST_STEP.as_secs()
        );
    }
    if let Some(warning) = long_step_warning(&calibration.step_ms) {
        tracing::warn!("{warning}");
    }
    if let Some((1, ms)) = calibration.step_ms.first().filter(|(_, ms)| *ms > 0.0) {
        crate::progress::fact(
            "Speed",
            format_args!("a token takes {ms:.1} ms, so {:.0} tok/s before drafts", 1e3 / ms),
        );
    }
    tracing::info!(
        "the price of a step was measured in {:.1} s ({} steps), in ms by rows: {}{held}{}",
        calibration.seconds,
        calibration.steps,
        table(&calibration.step_ms),
        calibration
            .chain_ms
            .iter()
            .zip(drafters)
            .map(|(chain, drafter)| format!(
                "; {} by drafts: {}",
                drafter.kind.name(),
                table(chain)
            ))
            .collect::<String>()
    );
}

/// Whether the memory of `device` is the system's ([`ares_gpu::Device::unified_memory`]).
fn shares_the_ram<B: Gpu>(device: &B::Device) -> bool {
    ares_gpu::Device::unified_memory(device)
}

/// The longest a step of a prompt takes on a load with an integrated device: a quarter of the
/// 20 s after which Linux's i915 driver ends a submission, so that two steps on their way at once
/// stay well below it. Such a device reads the prompts of a large model in steps of fewer rows
/// ([`RuntimeConfig::longest_step`]). The bound holds for integrated devices under CUDA and HIP
/// too ([`shares_the_ram`]: [`ares_gpu::Device::unified_memory`]), and for a discrete card in the
/// same load as an integrated one. Graphics cards alone are quicker, and what takes a mixture's
/// step long there is the drive, which no driver ends.
const LONGEST_STEP: std::time::Duration = std::time::Duration::from_secs(5);

/// The price of a step from which the load warns ([`long_step_warning`]): a quarter of the 20 s
/// after which Linux's i915 driver ends a submission, and a step that holds every other request
/// for seconds besides.
const LONG_STEP_MS: f64 = 5_000.0;

/// A warning when the measured price of a step (`(rows, ms)`) reaches [`LONG_STEP_MS`] at some
/// number of rows, naming the first such and the slowest. A driver that ends work running past
/// its limit (i915 after 20 s) loses the step's results without an error, and the replies come
/// out garbled: on an integrated GPU a step of a few hundred rows of a large model gets there
/// (#216).
fn long_step_warning(step_ms: &[(u32, f64)]) -> Option<String> {
    let (rows, ms) = *step_ms.iter().find(|(_, ms)| *ms >= LONG_STEP_MS)?;
    let (most_rows, most_ms) =
        *step_ms.iter().max_by(|a, b| a.1.total_cmp(&b.1)).expect("one step was found");
    let slowest = match most_rows == rows {
        true => String::new(),
        false => format!(", one of {most_rows} rows {:.1} s", most_ms / 1000.0),
    };
    Some(format!(
        "a step of {rows} rows took {:.1} s{slowest}. A driver may end work that runs that long \
         (i915 after 20 s) and lose the step's results without an error, and replies then come \
         out garbled: name a --ubatch-size whose step stays well below that (the prices by rows \
         follow)",
        ms / 1000.0
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_of_seconds_is_warned_of_with_the_first_and_the_slowest() {
        assert_eq!(long_step_warning(&[]), None);
        assert_eq!(long_step_warning(&[(1, 69.5), (64, 649.0), (512, 4917.0)]), None);
        // The 27B on an Arrow Lake iGPU, whose steps of 16 rows and more i915 ended at 20 s.
        let igpu = [(1, 863.4), (16, 20005.0), (32, 20005.0), (64, 20015.5), (512, 20015.5)];
        assert_eq!(
            long_step_warning(&igpu).unwrap(),
            "a step of 16 rows took 20.0 s, one of 512 rows 20.0 s. A driver may end work that \
             runs that long (i915 after 20 s) and lose the step's results without an error, and \
             replies then come out garbled: name a --ubatch-size whose step stays well below \
             that (the prices by rows follow)"
        );
        assert_eq!(
            long_step_warning(&[(1, 100.0), (512, 6000.0)]).unwrap(),
            "a step of 512 rows took 6.0 s. A driver may end work that runs that long (i915 \
             after 20 s) and lose the step's results without an error, and replies then come out \
             garbled: name a --ubatch-size whose step stays well below that (the prices by rows \
             follow)"
        );
    }
}
