//! Whether a mixture's DFlash drafter runs on a device of its own (`--draft-device`): measured at
//! the first load whose `--devices` leave a device of the machine unused, and kept per setup.
//!
//! The drafter there frees the head's device of its weights, ring and scratch (more slots for
//! experts there), and costs the step that only drafts the other device's speed and the
//! copies between the two. Which of the two wins depends on the devices, the model and the
//! drafter, so it is measured: beside the head, there, and beside again, each with
//! `acceptance::speed`; the drafter goes there where it is surely faster than both
//! measurements beside the head. `--draft-device` names the device, or `head`, and measures
//! nothing.
//!
//! The measurement has a limit ([`LIMIT`]), its two loads included: what they take is set aside
//! first, by the load before them, and each model is asked only as much as fits its share of the
//! rest ([`acceptance::speed_within`]). A model too slow for the least of that (a mixture whose
//! experts come from the drive took 25 minutes), or one that loads too slowly to leave the time,
//! keeps its drafter beside the head.

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use ares_hub::dir::write_whole;

use super::Files;
use crate::load::acceptance::{self, Asked, Within};
use crate::load::{LoadError, Loaded};
use crate::plan::{Backend, DraftDevice, LoadOptions};

/// What a verdict on the drafter's device holds for, beside the setup of its drafter
/// (`super::setup`): the way it is measured and judged. A verdict of another is measured again.
const WEIGH: u32 = 1;

/// The most the measurement takes, its loads included; the load after it, where one is needed,
/// comes on top.
pub(super) const LIMIT: Duration = Duration::from_secs(300);

/// The most the first of its three measurements takes, and each of the two after it, which ask
/// the same of a model that may be slower there: half as much again.
pub(super) const FIRST: Duration = Duration::from_secs(60);
pub(super) const LATER: Duration = Duration::from_secs(90);

/// The least the first has, however long the load before it took: that one may have read files
/// from the drive which the loads after it find in RAM.
pub(super) const FIRST_LEAST: Duration = Duration::from_secs(15);

/// The time of the first measurement where a load takes `load`: its part of what two loads leave
/// of [`LIMIT`]. `None` where not even one load ends within it.
fn first_share(load: Duration) -> Option<Duration> {
    // One part, and half as much again for each of the two after it.
    let part = LIMIT.saturating_sub(2 * load) / 4;
    (load + FIRST_LEAST < LIMIT).then(|| part.clamp(FIRST_LEAST, FIRST))
}

/// The time of the second measurement, with `left` of [`LIMIT`], where the load before it took
/// `load`: half of what another such load leaves.
fn second_share(left: Duration, load: Duration) -> Duration {
    (left.saturating_sub(load) / 2).min(LATER)
}

/// Whether a measurement may end in `share` that took `took` with the drafter elsewhere: no
/// place of a drafter makes a model twice as fast.
fn may_end(share: Duration, took: Duration) -> bool {
    !share.is_zero() && 2 * share >= took
}

/// A device of the machine: its backend and its driver's number.
pub(super) type Device = (Backend, u32);

/// The device the drafter of a load with `options` may run on: a device of the load's backend
/// that `--devices` leaves out, on a GPU the load does not use ([`free_among`]): on CUDA and
/// HIP one of a class this build runs, on Vulkan a discrete GPU (an integrated one would draft slower than the
/// model's card).
pub(super) fn free_device(options: &LoadOptions) -> Option<Device> {
    options.devices.as_ref()?;
    let (backend, _) = crate::load::devices::backend_of(options).ok()?;
    let candidates: Vec<Candidate> = match backend.vendor() {
        Some(vendor) => ares_cuda::devices_of(vendor)
            .ok()?
            .iter()
            .map(|info| Candidate {
                ordinal: info.ordinal,
                room: (info.check_class().is_ok() && !info.is_integrated())
                    .then(|| crate::load::vram::room_before(info)),
                uuid: info.uuid,
                pci: None,
            })
            .collect(),
        // Vulkan says what a device has free only once it is open: its size stands for its room
        // here, and the measurement decides.
        None => ares_vulkan::devices()
            .ok()?
            .iter()
            .map(|info| Candidate {
                ordinal: info.ordinal,
                room: (info.device_type == ares_vulkan::DeviceType::Discrete)
                    .then_some(info.total_memory),
                uuid: info.uuid,
                pci: info.pci.map(|p| [p.domain, p.bus, p.device, p.function]),
            })
            .collect(),
    };
    free_among(options, &candidates).map(|ordinal| (backend, ordinal))
}

/// A device of the load's backend, as [`free_among`] weighs it.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    ordinal: u32,
    /// What the drafter would have there; `None` where it does not go there (a class this build
    /// does not run, a GPU that is not discrete).
    room: Option<u64>,
    /// The GPU it is: Vulkan lists one GPU once for each driver that runs it (RADV and AMDVLK),
    /// under two numbers with the same `deviceUUID` and PCI address.
    uuid: [u8; 16],
    pci: Option<[u32; 4]>,
}

impl Candidate {
    /// Whether the two are one GPU. A UUID of zeros, which some drivers give, says nothing.
    fn same_gpu(&self, other: &Candidate) -> bool {
        (self.uuid != [0; 16] && self.uuid == other.uuid)
            || (self.pci.is_some() && self.pci == other.pci)
    }
}

/// Of the devices `candidates` of the load's backend, the one with the most room that a load
/// with `options` does not use, neither by its number nor by its GPU; `None` where `--devices`
/// is not given (a load takes every device) or leaves none out.
fn free_among(options: &LoadOptions, candidates: &[Candidate]) -> Option<u32> {
    let named = options.devices.as_ref()?;
    let used: Vec<&Candidate> = candidates.iter().filter(|c| named.contains(&c.ordinal)).collect();
    candidates
        .iter()
        .filter(|c| !named.contains(&c.ordinal) && !used.iter().any(|u| u.same_gpu(c)))
        .filter_map(|c| c.room.map(|room| (c.ordinal, room)))
        .max_by_key(|(_, room)| *room)
        .map(|(ordinal, _)| ordinal)
}

/// The name of the file of the verdict on `backend` beside the drafter's files: the setup does
/// not name the backend, and the devices of two backends are numbered apart.
fn verdict_file(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "device",
        Backend::Hip => "device-hip",
        Backend::Vulkan => "device-vulkan",
    }
}

/// The file of the verdict for `setup` on `backend`.
pub(super) fn verdict_path(files: &Files, setup: &str, backend: Backend) -> std::path::PathBuf {
    files.by_setup(setup, verdict_file(backend))
}

/// The verdict kept for `setup` (`super::setup`) on `backend`: `Some(Some(d))` where the drafter
/// runs on its device `d`, `Some(None)` where it stays beside the head, `None` where nothing is
/// kept.
pub(super) fn kept(files: &Files, setup: &str, backend: Backend) -> Option<Option<u32>> {
    let text = std::fs::read_to_string(verdict_path(files, setup, backend)).ok()?;
    read(&text, setup, backend)
}

/// A verdict's text for `setup` on `backend`, as [`keep`] writes it.
fn read(text: &str, setup: &str, backend: Backend) -> Option<Option<u32>> {
    let mut lines = text.lines();
    let verdict = lines.next()?.trim();
    if lines.next()? != format!("setup {setup} device-weigh {WEIGH}") {
        return None;
    }
    match verdict.strip_prefix(backend.device_prefix()) {
        Some(ordinal) => ordinal.parse().ok().map(Some),
        None => (verdict == "beside").then_some(None),
    }
}

/// The text of the verdict for `setup` on `backend`: the device (`CUDA1`, `Vulkan1`) or
/// `beside`, the setup, why.
fn text(setup: &str, backend: Backend, device: Option<u32>, why: &str) -> String {
    let verdict = device.map_or("beside".to_owned(), |d| backend.device_name(d));
    format!(
        "{verdict}\nsetup {setup} device-weigh {WEIGH}\n{why}\nmeasured by ares {}. Without this \
         file Ares measures again.\n",
        env!("CARGO_PKG_VERSION")
    )
}

/// Keeps the verdict for `setup` on `backend`; a verdict that cannot be written is measured
/// again.
pub(super) fn keep(files: &Files, setup: &str, backend: Backend, device: Option<u32>, why: &str) {
    let path = verdict_path(files, setup, backend);
    // A drafter by path that nothing was written of has no directory yet.
    let written = std::fs::create_dir_all(&files.dir)
        .and_then(|()| write_whole(&path, text(setup, backend, device, why).as_bytes()));
    if let Err(error) = written {
        tracing::warn!("{}: {error}: the next load measures again", path.display());
    }
}

/// What is measured beside the model: the device the drafter may go to, where the verdict is
/// kept, and what a load takes.
pub(super) struct Place<'a> {
    pub device: Device,
    pub files: &'a Files,
    pub setup: &'a str,
    /// What the load before the measurement took.
    pub load: Duration,
}

/// Measures the model `loaded` with its DFlash drafter beside the head, on the device of
/// `place`, and beside again (`options` are those it was loaded with), keeps the verdict for the
/// setup beside the drafter's files, and returns the model loaded as it is faster. A stop ends
/// the measurement with the model as it is loaded then, and so does its [`LIMIT`], with the
/// drafter beside the head and that verdict kept.
pub(super) fn weigh(
    loaded: Loaded,
    options: &LoadOptions,
    place: &Place<'_>,
    stop: &AtomicBool,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let mut measure = |loaded: Loaded, asked: &mut Option<Asked>, time: Duration| {
        match acceptance::speed_within(&loaded, asked, time, stop) {
            Ok(found) => Ok((loaded, found)),
            // As `super::speed_of`: the load that follows finds the memory given back.
            Err(error) => {
                loaded.unload();
                Err(error)
            }
        }
    };
    weigh_by(loaded, options, place, &Instant::now, &mut measure, one)
}

/// What measures a loaded model in at most the time it is given, asking what the first
/// measurement asked: the model back, and what was found.
pub(super) type Measure<'a> =
    dyn FnMut(Loaded, &mut Option<Asked>, Duration) -> Result<(Loaded, Within), LoadError> + 'a;

/// [`weigh`], with the model measured by `measure` and the time told by `now`.
pub(super) fn weigh_by(
    loaded: Loaded,
    options: &LoadOptions,
    place: &Place<'_>,
    now: &dyn Fn() -> Instant,
    measure: &mut Measure<'_>,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let Place { device: (backend, ordinal), files, setup, load } = *place;
    let name = backend.device_name(ordinal);
    tracing::info!(
        "drafter dflash: whether it is faster on {name}, a device the model does not use, is \
         measured at the first load with these devices and options: beside the model's head, \
         there, and beside it again (three loads, given up after {} minutes); --draft-device \
         {name} or --draft-device head chooses without a measurement",
        LIMIT.as_secs() / 60
    );
    let begun = now();
    let elapsed = || now().saturating_duration_since(begun);
    let left = || LIMIT.saturating_sub(elapsed());
    let given_up = |place: &str, why: &str| {
        let why = format!("given up after {:.0} s: {place} {why}", elapsed().as_secs_f64());
        tracing::warn!(
            "drafter dflash: it stays beside the head, not measured to be the faster place: the \
             measurement was {why}; --draft-device {name} puts it there, and without {} the next \
             load measures again",
            verdict_path(files, setup, backend).display()
        );
        keep(files, setup, backend, None, &why);
    };
    let limit = LIMIT.as_secs();
    let Some(share) = first_share(load) else {
        let load = load.as_secs_f64();
        given_up("it", &format!("loads in {load:.0} s, and all of it may take {limit} s"));
        return Ok(loaded);
    };
    // Why a later measurement is not begun, whose load took `load` and left it `share`.
    let no_time = |share: Duration, load: Duration, took: Duration| {
        format!(
            "it was not measured: its load took {:.0} s, which leaves {:.0} of the {limit} s for \
             what took {:.0} s before",
            load.as_secs_f64(),
            share.as_secs_f64(),
            took.as_secs_f64()
        )
    };
    let mut asked = None;
    let (loaded, found) = measure(loaded, &mut asked, share)?;
    let first = match found {
        Within::Speed(speed) => speed,
        Within::TooSlow(why) => {
            given_up("beside the head", &why);
            return Ok(loaded);
        }
        Within::Stopped => return Ok(loaded),
    };
    let took = asked.map_or(Duration::ZERO, |asked: Asked| asked.took);
    let loading = now();
    loaded.unload();
    let there =
        LoadOptions { draft_device: Some(DraftDevice::Own(ordinal, None)), ..options.clone() };
    let away = match one(&there) {
        Ok(away) => away,
        // Another model of this server makes room, and a stop loads nothing.
        Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why)),
        Err(error) => {
            let why = format!("the load with the drafter on {name} failed: {error}");
            tracing::warn!("drafter dflash: it stays beside the head: {why}");
            keep(files, setup, backend, None, &why);
            return one(options);
        }
    };
    let load = now().saturating_duration_since(loading);
    let share = second_share(left(), load);
    if !may_end(share, took) {
        given_up(&format!("with the drafter on {name}"), &no_time(share, load, took));
        away.unload();
        return one(options);
    }
    let (away, found) = measure(away, &mut asked, share)?;
    let measured = match found {
        Within::Speed(speed) => speed,
        Within::TooSlow(why) => {
            given_up(&format!("with the drafter on {name}"), &why);
            away.unload();
            return one(options);
        }
        Within::Stopped => return Ok(away),
    };
    let loading = now();
    away.unload();
    let (before, said_before) = measured.pays_against(&first);
    let beside = |said: String| {
        let said = format!("{said}; measured in {:.0} s", elapsed().as_secs_f64());
        tracing::info!("drafter dflash: it stays beside the head ({said})");
        keep(files, setup, backend, None, &said);
    };
    // Not faster than the first measurement: no second one makes it faster than both.
    if !before {
        beside(format!("not surely faster there than beside the head: {said_before}"));
        return one(options);
    }
    let again = one(options)?;
    let load = now().saturating_duration_since(loading);
    let share = left().min(LATER);
    if !may_end(share, took) {
        given_up("beside the head again", &no_time(share, load, took));
        return Ok(again);
    }
    let (again, found) = measure(again, &mut asked, share)?;
    let second = match found {
        Within::Speed(speed) => speed,
        Within::TooSlow(why) => {
            given_up("beside the head again", &why);
            return Ok(again);
        }
        Within::Stopped => return Ok(again),
    };
    let (pays, said_after) = measured.pays_against(&second);
    let said = format!(
        "against the first measurement beside the head {said_before}; against the second \
         {said_after}"
    );
    if !pays {
        beside(format!("not surely faster there than both: {said}"));
        return Ok(again);
    }
    let said =
        format!("faster there than both: {said}; measured in {:.0} s", elapsed().as_secs_f64());
    keep(files, setup, backend, Some(ordinal), &said);
    tracing::info!("drafter dflash: it runs on {name}, a device of its own ({said})");
    again.unload();
    match one(&there) {
        Err(LoadError::NoRoom(why)) => Err(LoadError::NoRoom(why)),
        // The device lost room since it was measured: this load has the drafter beside the
        // head, and the next tries the verdict again.
        Err(error) => {
            tracing::warn!(
                "drafter dflash: the load with it on {name} failed, so it is loaded \
                 beside the model's head: {error}"
            );
            one(options)
        }
        away => away,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verdict_reads_back_for_its_setup_and_backend_alone() {
        for backend in [Backend::Cuda, Backend::Hip, Backend::Vulkan] {
            for device in [Some(1), Some(12), None] {
                let written = text("ares 0 weigh 3 devices Some([0])", backend, device, "why");
                let setup = "ares 0 weigh 3 devices Some([0])";
                assert_eq!(read(&written, setup, backend), Some(device));
                assert_eq!(read(&written, "ares 0 weigh 3 devices Some([1])", backend), None);
            }
        }
        assert_eq!(read("CUDAx\nsetup s device-weigh 1\n", "s", Backend::Cuda), None);
        assert_eq!(read("Vulkan1\nsetup s device-weigh 1\n", "s", Backend::Cuda), None);
        assert_eq!(read("CUDA1\nsetup s device-weigh 1\n", "s", Backend::Vulkan), None);
        assert_eq!(read("Vulkan1\nsetup s device-weigh 1\n", "s", Backend::Vulkan), Some(Some(1)));
        let other = read("beside\nsetup s device-weigh 0\n", "s", Backend::Cuda);
        assert_eq!(other, None, "measured another way");
        assert_ne!(verdict_file(Backend::Cuda), verdict_file(Backend::Vulkan));
    }

    /// The shares of the three measurements and two loads as long as the one before them never
    /// pass the limit, and a load as long as the 35B's leaves the first its whole minute.
    #[test]
    fn two_loads_are_set_aside_before_the_measurements_share_the_limit() {
        assert_eq!(first_share(Duration::ZERO), Some(FIRST));
        assert_eq!(first_share(Duration::from_secs(28)), Some(FIRST));
        assert_eq!(first_share(Duration::from_secs(70)), Some(Duration::from_secs(40)));
        assert_eq!(first_share(Duration::from_secs(200)), Some(FIRST_LEAST));
        assert_eq!(first_share(LIMIT), None);
        for seconds in 0..=120 {
            let load = Duration::from_secs(seconds);
            let first = first_share(load).unwrap();
            let second = second_share(LIMIT - first - load, load);
            assert!(2 * second >= 3 * first, "{seconds} s: {first:?}, then {second:?}");
            assert!(first + 2 * load + 2 * second <= LIMIT, "{seconds} s");
        }
        assert_eq!(second_share(Duration::from_secs(80), Duration::from_secs(90)), Duration::ZERO);
        assert!(!may_end(Duration::ZERO, Duration::ZERO));
        assert!(may_end(Duration::from_secs(20), Duration::from_secs(40)));
        assert!(!may_end(Duration::from_secs(19), Duration::from_secs(40)));
    }

    /// A device of `ordinal` with `room` on the GPU `gpu` (its UUID and PCI address).
    fn candidate(ordinal: u32, room: Option<u64>, gpu: u8) -> Candidate {
        Candidate { ordinal, room, uuid: [gpu; 16], pci: Some([0, u32::from(gpu), 0, 0]) }
    }

    #[test]
    fn the_free_device_is_one_the_load_leaves_out_with_the_most_room() {
        let rooms = [
            candidate(0, Some(10 << 30), 1),
            candidate(1, Some(11 << 30), 2),
            candidate(2, Some(4 << 30), 3),
            candidate(3, None, 4),
        ];
        let mut options = LoadOptions::new("m");
        assert_eq!(free_among(&options, &rooms), None, "a load takes every device");
        options.devices = Some(vec![0]);
        assert_eq!(free_among(&options, &rooms), Some(1));
        options.devices = Some(vec![1, 0]);
        assert_eq!(free_among(&options, &rooms), Some(2));
        options.devices = Some(vec![0, 1, 2]);
        assert_eq!(free_among(&options, &rooms), None, "the drafter does not go to device 3");
    }

    /// One AMD card under RADV and AMDVLK is two Vulkan devices of one GPU: with the model on
    /// one of them, the other is not a device of the drafter's own, by its UUID or its PCI
    /// address alone.
    #[test]
    fn a_device_of_the_models_gpu_under_another_driver_is_not_free() {
        let mut options = LoadOptions::new("m");
        options.devices = Some(vec![0]);
        let twins = [candidate(0, Some(16 << 30), 1), candidate(1, Some(16 << 30), 1)];
        assert_eq!(free_among(&options, &twins), None);
        let other = [twins[0], twins[1], candidate(2, Some(8 << 30), 2)];
        assert_eq!(free_among(&options, &other), Some(2));
        let by_uuid = [twins[0], Candidate { pci: None, ..twins[1] }];
        assert_eq!(free_among(&options, &by_uuid), None, "the same UUID");
        let by_pci = [twins[0], Candidate { uuid: [9; 16], ..twins[1] }];
        assert_eq!(free_among(&options, &by_pci), None, "the same PCI address");
        let unknown = [
            Candidate { uuid: [0; 16], pci: None, ..twins[0] },
            Candidate { uuid: [0; 16], pci: None, ..twins[1] },
        ];
        assert_eq!(free_among(&options, &unknown), Some(1), "UUIDs of zeros say nothing");
    }
}
