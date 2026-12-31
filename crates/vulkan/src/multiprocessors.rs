//! How many multiprocessors (NVIDIA) or compute units (AMD) a device has: what the attention
//! planner cuts a step for ([`PlanConfig::new`](crate::PlanConfig::new)), as `ares_cuda`'s does by
//! the count its driver reports.
//!
//! Core Vulkan has no such number. NVIDIA's drivers and AMD's report it by extensions
//! ([`reported_multiprocessors`](crate::instance::reported_multiprocessors)), so on their cards it
//! is a fact and the same at every load. On other devices (Intel's) it is measured, once for the
//! process, by how many large workgroups the device runs at once.

use std::collections::VecDeque;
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
    /// (under a second, the first time in a process).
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
const FAST: usize = 3;
const TRIES: usize = 96;

/// The rounds before a launch and after it whose launches of one workgroup it is compared with.
const NEAR: usize = 16;

/// How much longer than one workgroup's a launch is that needs a second turn: twice as long, and
/// less where other work makes both longer.
const LONGER: f32 = 1.4;

/// The most workgroups, on a ladder up to `limit`, that a launch runs in the time of one, by
/// `time` (the milliseconds of one launch of so many).
///
/// Each launch is compared with the fastest launch of one workgroup of the [`NEAR`] rounds before
/// it and after it. Both what it is compared with and how near that is matter:
/// - **Never one of another moment.** A card that was idle runs at a fraction of its clocks for up
///   to a second, and they rise at any point of the ladder. (Compared with the fastest launch of
///   the whole ladder, an RTX 4070 whose clocks rose half way up had even one workgroup look slow,
///   and was taken for a device of one multiprocessor: one item for each KV head, and the 27B at 9
///   tokens a second after 16K tokens instead of 42, #490.) Clocks that rise near a launch only
///   make it look slow, and another try is not near.
/// - **Never one or two alone.** Other work on the card makes launches longer, those of one
///   workgroup too, and a launch of two turns is as fast as one of those. Of some sixty at least
///   one ran alone, as long as other work leaves any alone, so a few fast launches show that so
///   many fit, however many were slow.
fn most_at_once(limit: u32, time: &mut dyn FnMut(u32) -> Result<f32>) -> Result<u32> {
    // The launches of one workgroup of the last rounds, two a round: what comes before the first
    // launch of a number is what came after the last of the number before.
    let mut ones = VecDeque::with_capacity(4 * NEAR + 2);
    let single =
        |ones: &mut VecDeque<f32>, time: &mut dyn FnMut(u32) -> Result<f32>| -> Result<()> {
            for _ in 0..2 {
                ones.push_back(time(1)?);
            }
            Ok(())
        };
    for _ in 0..NEAR {
        single(&mut ones, time)?;
    }
    let mut fits = |n: u32| -> Result<bool> {
        // The launches that wait for the rounds after them.
        let mut waiting = VecDeque::with_capacity(NEAR);
        ones.drain(..ones.len() - 2 * NEAR);
        let mut fast = 0;
        for round in 0..TRIES + NEAR - 1 {
            if round < TRIES {
                waiting.push_back(time(n)?);
            }
            single(&mut ones, time)?;
            if round + 1 < NEAR {
                continue;
            }
            let base = ones.iter().copied().fold(f32::MAX, f32::min);
            ones.drain(..2);
            if waiting.pop_front().is_some_and(|took| took <= LONGER * base) {
                fast += 1;
                if fast == FAST {
                    return Ok(true);
                }
            }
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

    /// Other work on a device: the share of launches it makes longer, in percent, and whether
    /// those come in runs of up to 40 or each by itself.
    #[derive(Clone, Copy, Debug)]
    struct Other {
        percent: u64,
        runs: bool,
    }

    /// A device of `n` multiprocessors that was idle: its clocks rise tenfold in steps from the
    /// launch `rise` on, and `other` work makes launches longer by one or two turns.
    fn device(n: u32, rise: u32, other: Other, seed: u64) -> impl FnMut(u32) -> Result<f32> {
        let (mut state, mut launches) = (seed * 2 + 1, 0u32);
        let mut random = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % below
        };
        let (mut busy, mut alone) = (0, 0);
        move |groups| {
            launches += 1;
            let clock = match launches.saturating_sub(rise) {
                0 => 1.0,
                1..=20 => 1.4,
                21..=60 => 3.0,
                _ => 10.0,
            };
            if busy == 0 && alone == 0 {
                if other.runs {
                    busy = 1 + random(40);
                    alone = busy * (100 - other.percent) / other.percent;
                } else if random(100) < other.percent {
                    busy = 1;
                } else {
                    alone = 1;
                }
            }
            let mut turns = groups.div_ceil(n);
            if busy > 0 {
                busy -= 1;
                turns += 1 + random(2) as u32;
            } else {
                alone -= 1;
            }
            Ok(0.5 / clock * turns as f32)
        }
    }

    /// Also where other work makes four launches of five longer: what a launch is compared with
    /// ran alone.
    #[test]
    fn a_device_whose_clocks_rise_beside_other_work_measures_the_same_every_time() {
        let shares = [(0, false), (20, false), (35, false), (50, false), (65, false), (80, false)];
        let runs = [(20, true), (50, true), (80, true)];
        for (percent, runs) in shares.into_iter().chain(runs) {
            let other = Other { percent, runs };
            for (n, wanted) in [(46, 46), (28, 27), (64, 64), (8, 8), (1, 1)] {
                for seed in 0..200 {
                    let rise = seed as u32 * 17 % 2400;
                    assert_eq!(
                        most_at_once(1024, &mut device(n, rise, other, seed)).unwrap(),
                        wanted,
                        "{n} multiprocessors, clocks that rise at launch {rise}, {other:?}, seed \
                         {seed}"
                    );
                }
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
                    let begun = std::time::Instant::now();
                    let count = measure(&device).unwrap();
                    println!("{count} after {:.2} s", begun.elapsed().as_secs_f64());
                    count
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
