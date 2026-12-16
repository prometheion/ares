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

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ares_hub::dir::write_whole;

use super::{Files, speed_of};
use crate::load::{LoadError, Loaded, acceptance};
use crate::plan::{Backend, DraftDevice, LoadOptions};

/// What a verdict on the drafter's device holds for, beside the setup of its drafter
/// (`super::setup`): the way it is measured and judged. A verdict of another is measured again.
const WEIGH: u32 = 1;

/// The device the drafter of a load with `options` may run on: a CUDA device of the machine
/// that `--devices` leaves out, of a class this build runs ([`free_among`]).
pub(super) fn free_device(options: &LoadOptions) -> Option<u32> {
    options.devices.as_ref()?;
    let known = ares_cuda::devices().ok()?;
    let rooms: Vec<(u32, u64)> = known
        .iter()
        .filter(|info| info.check_class().is_ok())
        .map(|info| (info.ordinal, crate::load::vram::room_before(info)))
        .collect();
    free_among(options, &rooms)
}

/// Of the CUDA devices `rooms` (ordinal, room), the one with the most room that a load with
/// `options` does not use; `None` where `--devices` is not given (a load takes every device),
/// names another backend, or leaves none out.
fn free_among(options: &LoadOptions, rooms: &[(u32, u64)]) -> Option<u32> {
    let named = options.devices.as_ref()?;
    if options.device_backend.is_some_and(|b| b != Backend::Cuda)
        || options.backend.is_some_and(|b| b != Backend::Cuda)
    {
        return None;
    }
    let free = rooms.iter().filter(|(ordinal, _)| !named.contains(ordinal));
    free.max_by_key(|(_, room)| *room).map(|(ordinal, _)| *ordinal)
}

/// The verdict kept for `setup` (`super::setup`): `Some(Some(d))` where the drafter runs on
/// CUDA device `d`, `Some(None)` where it stays beside the head, `None` where nothing is kept.
pub(super) fn kept(files: &Files, setup: &str) -> Option<Option<u32>> {
    let text = std::fs::read_to_string(files.by_setup(setup, "device")).ok()?;
    read(&text, setup)
}

/// A verdict's text for `setup`, as [`keep`] writes it.
fn read(text: &str, setup: &str) -> Option<Option<u32>> {
    let mut lines = text.lines();
    let verdict = lines.next()?.trim();
    if lines.next()? != format!("setup {setup} device-weigh {WEIGH}") {
        return None;
    }
    match verdict.strip_prefix("CUDA") {
        Some(ordinal) => ordinal.parse().ok().map(Some),
        None => (verdict == "beside").then_some(None),
    }
}

/// The text of the verdict for `setup`: the device (`CUDA1`) or `beside`, the setup, why.
fn text(setup: &str, device: Option<u32>, why: &str) -> String {
    let verdict = device.map_or("beside".to_owned(), |d| format!("CUDA{d}"));
    format!(
        "{verdict}\nsetup {setup} device-weigh {WEIGH}\n{why}\nmeasured by ares {}. Without this \
         file Ares measures again.\n",
        env!("CARGO_PKG_VERSION")
    )
}

/// Keeps the verdict for `setup`; a verdict that cannot be written is measured again.
pub(super) fn keep(files: &Files, setup: &str, device: Option<u32>, why: &str) {
    let path = files.by_setup(setup, "device");
    // A drafter by path that nothing was written of has no directory yet.
    let written = std::fs::create_dir_all(&files.dir)
        .and_then(|()| write_whole(&path, text(setup, device, why).as_bytes()));
    if let Err(error) = written {
        tracing::warn!("{}: {error}: the next load measures again", path.display());
    }
}

/// Measures the model `loaded` with its DFlash drafter beside the head, on CUDA device
/// `ordinal`, and beside again (`options` are those it was loaded with), keeps the verdict for
/// `setup` beside the drafter's files, and returns the model loaded as it is faster. A stop
/// ends the measurement with the model as it is loaded then.
pub(super) fn weigh(
    loaded: Loaded,
    options: &LoadOptions,
    ordinal: u32,
    files: &Files,
    setup: &str,
    stop: &AtomicBool,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    weigh_by(loaded, options, ordinal, files, setup, &mut |loaded| speed_of(loaded, stop), one)
}

/// What measures a loaded model: the model back, and its speed, `None` where a stop ended it.
pub(super) type Measure<'a> =
    dyn FnMut(Loaded) -> Result<(Loaded, Option<acceptance::Speed>), LoadError> + 'a;

/// [`weigh`], with the model measured by `measure`.
pub(super) fn weigh_by(
    loaded: Loaded,
    options: &LoadOptions,
    ordinal: u32,
    files: &Files,
    setup: &str,
    measure: &mut Measure<'_>,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    tracing::info!(
        "drafter dflash: whether it is faster on CUDA{ordinal}, a device the model does not use, \
         is measured at the first load with these devices and options: beside the model's head, \
         there, and beside it again (three loads)"
    );
    let begun = Instant::now();
    let (loaded, first) = measure(loaded)?;
    let Some(first) = first else { return Ok(loaded) };
    loaded.unload();
    let there =
        LoadOptions { draft_device: Some(DraftDevice::Own(ordinal, None)), ..options.clone() };
    let away = match one(&there) {
        Ok(away) => away,
        // Another model of this server makes room, and a stop loads nothing.
        Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why)),
        Err(error) => {
            let why = format!("the load with the drafter on CUDA{ordinal} failed: {error}");
            tracing::warn!("drafter dflash: it stays beside the head: {why}");
            keep(files, setup, None, &why);
            return one(options);
        }
    };
    let (away, measured) = measure(away)?;
    let Some(measured) = measured else { return Ok(away) };
    away.unload();
    let (again, second) = measure(one(options)?)?;
    let Some(second) = second else { return Ok(again) };
    let (before, said_before) = measured.pays_against(&first);
    let (after, said_after) = measured.pays_against(&second);
    let pays = before && after;
    let said = format!(
        "{}: against the first measurement beside the head {said_before}; against the second \
         {said_after}; measured in {:.0} s",
        if pays { "faster there than both" } else { "not surely faster there than both" },
        begun.elapsed().as_secs_f64()
    );
    keep(files, setup, pays.then_some(ordinal), &said);
    if !pays {
        tracing::info!("drafter dflash: it stays beside the head ({said})");
        return Ok(again);
    }
    tracing::info!("drafter dflash: it runs on CUDA{ordinal}, a device of its own ({said})");
    again.unload();
    match one(&there) {
        Err(LoadError::NoRoom(why)) => Err(LoadError::NoRoom(why)),
        // The device lost room since it was measured: this load has the drafter beside the
        // head, and the next tries the verdict again.
        Err(error) => {
            tracing::warn!(
                "drafter dflash: the load with it on CUDA{ordinal} failed, so it is loaded \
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
    fn a_verdict_reads_back_for_its_setup_alone() {
        for device in [Some(1), Some(12), None] {
            let written = text("ares 0 weigh 3 devices Some([0])", device, "why");
            assert_eq!(read(&written, "ares 0 weigh 3 devices Some([0])"), Some(device));
            assert_eq!(read(&written, "ares 0 weigh 3 devices Some([1])"), None);
        }
        assert_eq!(read("CUDAx\nsetup s device-weigh 1\n", "s"), None);
        assert_eq!(read("Vulkan1\nsetup s device-weigh 1\n", "s"), None);
        assert_eq!(read("beside\nsetup s device-weigh 0\n", "s"), None, "measured another way");
    }

    #[test]
    fn the_free_device_is_one_the_load_leaves_out_with_the_most_room() {
        let rooms: [(u32, u64); 3] = [(0, 10 << 30), (1, 11 << 30), (2, 4 << 30)];
        let mut options = LoadOptions::new("m");
        assert_eq!(free_among(&options, &rooms), None, "a load takes every device");
        options.devices = Some(vec![0]);
        assert_eq!(free_among(&options, &rooms), Some(1));
        options.devices = Some(vec![1, 0]);
        assert_eq!(free_among(&options, &rooms), Some(2));
        options.devices = Some(vec![0, 1, 2]);
        assert_eq!(free_among(&options, &rooms), None);
        options.devices = Some(vec![0]);
        options.backend = Some(Backend::Vulkan);
        assert_eq!(free_among(&options, &rooms), None, "the drafter's kernels are CUDA's");
    }
}
