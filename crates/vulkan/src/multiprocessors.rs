//! How many multiprocessors (NVIDIA) or compute units (AMD) a device has: what the attention
//! planner cuts a step for ([`PlanConfig::new`](crate::PlanConfig::new)), as `ares_cuda`'s does by
//! the count its driver reports.
//!
//! Core Vulkan has no such number. NVIDIA's drivers and AMD's report it by extensions
//! ([`reported_multiprocessors`](crate::instance::reported_multiprocessors)), so on their cards it
//! is a fact and the same at every load. On other devices (Intel's) it is measured, once for the
//! process, by how many large workgroups the device runs at once.

use std::sync::{Mutex, PoisonError};

use crate::device::Device;
use crate::error::Result;
use crate::memory::DeviceBuffer;
use crate::module::{Args, Module};
use crate::stream::{Event, Stream};
use crate::weights::image;

/// The multiprocessors of a device ([`Device::multiprocessors`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiprocessors {
    pub count: u32,
    /// Whether the count was measured, since the driver reports none.
    pub measured: bool,
}

/// A device's number and UUID.
type Key = (u32, [u8; 16]);

/// The counts measured in this process, by the device's number and UUID: every part of every
/// model on a device then cuts its steps alike, and only the first pays for the measurement.
static MEASURED: Mutex<Vec<(Key, u32)>> = Mutex::new(Vec::new());

impl Device {
    /// How many multiprocessors the device has: what its driver reports, or what was measured
    /// (about 0.3 s, the first time in a process).
    pub fn multiprocessors(&self) -> Result<Multiprocessors> {
        if let Some(count) = self.physical().multiprocessors {
            return Ok(Multiprocessors { count, measured: false });
        }
        let key = (self.info().ordinal, self.info().uuid);
        // Held while it is measured: a second caller waits for the first one's count.
        let mut kept = MEASURED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, count)) = kept.iter().find(|(k, _)| *k == key) {
            return Ok(Multiprocessors { count: *count, measured: true });
        }
        let count = measure(self)?;
        kept.push((key, count));
        Ok(Multiprocessors { count, measured: true })
    }
}

/// How many of the largest workgroups (up to 1024 invocations) the device runs at once, measured:
/// a kernel that spins on dependent arithmetic is launched with a growing number of workgroups;
/// while each has a multiprocessor of its own, the launch takes as long as one, and past that some
/// share one and it takes twice as long.
fn measure(device: &Device) -> Result<u32> {
    let size = device.physical().max_workgroup_size.min(1024) / 32 * 32;
    let probe = Module::load(device, image("attn_probe")?)?.function_with("main", &[(0, size)])?;
    let out = DeviceBuffer::new(device, 4 * 4096)?;
    let stream = Stream::new(device)?;
    let (start, stop) = (Event::timed(device)?, Event::timed(device)?);
    let limit = device.physical().max_work_group_count[0].min(1024);
    let mut time = |groups: u32| -> Result<f32> {
        start.record(&stream)?;
        // SAFETY: the kernel writes one float per workgroup into `out`, which holds 4096.
        unsafe {
            probe.launch(&stream, [groups, 1, 1], Args::new().ptr(out.ptr()).u32(8192))?;
        }
        stop.record(&stream)?;
        stop.synchronize()?;
        stop.elapsed_ms_since(&start)
    };
    most_at_once(limit, &mut time)
}

/// How often a launch must be as fast as one workgroup, and of how many tries.
const FAST: u32 = 3;
const TRIES: u32 = 40;

/// The most workgroups, on a ladder up to `limit`, that a launch runs in the time of one, by
/// `time` (the milliseconds of one launch of so many).
///
/// Each launch is compared with launches of one workgroup right before and after it, never with
/// one of another moment: a card that was idle runs at a fraction of its clocks for up to a
/// second, and they rise at any point of the ladder. (Compared with the fastest launch of the
/// whole ladder, an RTX 4070 whose clocks rose half way up had even one workgroup look slow, and
/// was taken for a device of one multiprocessor: one item for each KV head, and the 27B at 9
/// tokens a second after 16K tokens instead of 42, #490.) Other work on the card makes a launch
/// longer and never shorter, so a few fast ones show that so many fit, however many were slow.
fn most_at_once(limit: u32, time: &mut dyn FnMut(u32) -> Result<f32>) -> Result<u32> {
    let mut single =
        |time: &mut dyn FnMut(u32) -> Result<f32>| -> Result<f32> { Ok(time(1)?.min(time(1)?)) };
    let mut fits = |n: u32| -> Result<bool> {
        let mut before = single(time)?;
        let mut fast = 0;
        for _ in 0..TRIES {
            let took = time(n)?;
            let after = single(time)?;
            if took <= 1.5 * before.min(after) {
                fast += 1;
                if fast == FAST {
                    return Ok(true);
                }
            }
            before = after;
        }
        Ok(false)
    };
    let (mut n, mut most, mut slow) = (1u32, 1, 0);
    while n < limit {
        n = (n + (n / 8).max(1)).min(limit);
        if fits(n)? {
            (most, slow) = (n, 0);
        } else {
            slow += 1;
            // Two numbers in a row that do not fit: more do not either.
            if slow == 2 {
                break;
            }
        }
    }
    Ok(most)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device of `n` multiprocessors that was idle: its clocks rise tenfold in steps from the
    /// launch `rise` on, and other work on it makes one launch in five up to three times as long.
    fn device(n: u32, rise: u32, seed: u64) -> impl FnMut(u32) -> Result<f32> {
        let (mut state, mut launches) = (seed * 2 + 1, 0u32);
        move |groups| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            launches += 1;
            let clock = match launches.saturating_sub(rise) {
                0 => 1.0,
                1..=20 => 1.4,
                21..=60 => 3.0,
                _ => 10.0,
            };
            let other = if state.is_multiple_of(5) { 1.0 + (state >> 8 & 1) as f32 } else { 0.0 };
            Ok(0.5 / clock * (groups.div_ceil(n) as f32 + other))
        }
    }

    #[test]
    fn a_device_whose_clocks_rise_measures_the_same_every_time() {
        for (n, wanted) in [(46, 46), (28, 27), (64, 64), (8, 8), (1, 1)] {
            for seed in 0..500 {
                let rise = seed as u32 * 7 % 600;
                assert_eq!(
                    most_at_once(1024, &mut device(n, rise, seed)).unwrap(),
                    wanted,
                    "{n} multiprocessors, clocks that rise at launch {rise}, seed {seed}"
                );
            }
        }
    }

    #[test]
    fn a_device_that_never_slows_down_has_the_most_it_may_run() {
        assert_eq!(most_at_once(100, &mut |_| Ok(1.0)).unwrap(), 100);
    }

    /// Where the driver reports the count, the measurement must find it, to the step of its
    /// ladder below it, and the same every time.
    #[test]
    fn the_devices_measure_what_their_drivers_report() {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return;
        }
        for ordinal in crate::test_devices().expect("the Vulkan loader") {
            let device = Device::open(ordinal).expect("open device");
            // At rest for three seconds before every other one: the card's clocks fall then.
            let counts: Vec<u32> = (0..8)
                .map(|i| {
                    std::thread::sleep(std::time::Duration::from_secs(i % 2 * 3));
                    measure(&device).unwrap()
                })
                .collect();
            let reported = device.physical().multiprocessors;
            println!("{}: measured {counts:?}, reported {reported:?}", device.info().name);
            assert!(counts.iter().all(|n| *n == counts[0]), "{counts:?}");
            if let Some(reported) = reported {
                let near = reported * 8 / 9..=reported;
                assert!(near.contains(&counts[0]), "{} of {reported}", counts[0]);
            }
        }
    }
}
