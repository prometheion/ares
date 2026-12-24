//! The threads that compute experts, and where they sit.
//!
//! Workers only compute: they take [`LayerJob`]s from a queue and run their
//! tasks. Tasks are claimed one at a time, so cores of different speed share
//! a job by how fast each one is, without the pool knowing their speeds.
//!
//! A worker that finds nothing spins for a while before it sleeps: the jobs
//! of a step come a few milliseconds apart and each takes a fraction of one,
//! so a worker that had to be woken would arrive when the job is over.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{CpuError, Features, LayerJob, MEASURED, Team, ThreadSpeed, thread_speed};

/// The logical CPUs this process may run on, by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    /// The first thread of every performance core (of every core, on a CPU
    /// with one kind of core).
    pub performance: Vec<usize>,
    /// The other threads of those cores, in the order of their cores.
    pub siblings: Vec<usize>,
    /// The efficiency cores.
    pub efficiency: Vec<usize>,
}

/// Reads a list like `0-3,8,10-11` as the kernel prints CPU sets.
fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|p| !p.is_empty()) {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        if let (Ok(first), Ok(last)) = (first.trim().parse::<usize>(), last.trim().parse::<usize>())
        {
            cpus.extend(first..=last);
        }
    }
    cpus
}

fn read_cpu_list(path: &str) -> Vec<usize> {
    std::fs::read_to_string(path).map(|text| parse_cpu_list(&text)).unwrap_or_default()
}

/// The CPUs the scheduler lets this process use.
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: an all-zero set is a valid `cpu_set_t`, and the call writes at
    // most its size into it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|cpu| libc::CPU_ISSET(*cpu, &set)).collect()
    }
}

impl Topology {
    /// The topology of this machine, from sysfs: the kinds of core as the
    /// kernel's PMUs name them (`cpu_core`, `cpu_atom`) and each core's
    /// threads. A machine without that split has performance cores only.
    pub fn read() -> Self {
        let allowed = allowed_cpus();
        let efficiency = read_cpu_list("/sys/devices/cpu_atom/cpus");
        Self::from_lists(&allowed, &efficiency, |cpu| {
            read_cpu_list(&format!(
                "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ))
        })
    }

    /// Sorts `allowed` into kinds: `efficiency` names the efficiency cores,
    /// `threads_of(cpu)` the logical CPUs of `cpu`'s core.
    fn from_lists(
        allowed: &[usize],
        efficiency: &[usize],
        threads_of: impl Fn(usize) -> Vec<usize>,
    ) -> Self {
        let mut topology = Self::default();
        for cpu in allowed {
            if efficiency.contains(cpu) {
                topology.efficiency.push(*cpu);
            } else if threads_of(*cpu)
                .iter()
                .filter(|t| allowed.contains(t))
                .min()
                .is_none_or(|t| t == cpu)
            {
                topology.performance.push(*cpu);
            } else {
                topology.siblings.push(*cpu);
            }
        }
        topology
    }
}

/// Which logical CPU each worker is bound to, and which are left to the other
/// threads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// One entry per worker; `None` leaves the worker to the scheduler.
    pub cpus: Vec<Option<usize>>,
    /// The logical CPUs no worker is bound to, where the threads that drive
    /// the step and the I/O threads run ([`CpuPool::free_cpus`]). Empty when
    /// the placement sets none aside: the scheduler places those threads.
    pub free: Vec<usize>,
}

impl Placement {
    /// A worker on each of `cpus`.
    pub fn pinned(cpus: &[usize]) -> Self {
        Self { cpus: cpus.iter().map(|cpu| Some(*cpu)).collect(), free: Vec::new() }
    }

    /// `workers` workers that the scheduler places.
    pub fn unpinned(workers: usize) -> Self {
        Self { cpus: vec![None; workers], free: Vec::new() }
    }

    /// The placement the engine uses on a machine with `topology`: one
    /// worker on the first thread of every performance core but `reserved`
    /// of them, and one on every efficiency core; on a CPU without a second
    /// thread per core, one core more is left to the I/O threads.
    ///
    /// The reserved cores are for the threads that must not wait behind a
    /// worker: the conductor and the device threads, which spin through a
    /// step. The second threads of the performance cores get no worker: a
    /// second worker on a core shares its vector units with the first, and
    /// those threads are where the I/O threads run. A CPU without them has
    /// no such place, and a worker spins between the jobs of a step, so
    /// every core is busy through the step and a thread woken by each
    /// completion of a read waited for one (on the test machine's 14 cores
    /// 0.2 ms per wake-up, and an expert's reads took 3.6 to 5 ms against the
    /// drive's 2.0). The core left to them is an efficiency core where there
    /// are any, the cheapest a worker gives up: their work is microseconds
    /// per completion. Nothing here is a count of this or that CPU: what the
    /// system reports decides, and how fast each worker's core is, the
    /// worker measures itself.
    pub fn for_machine(topology: &Topology, reserved: usize) -> Self {
        let mut efficiency = topology.efficiency.clone();
        let mut skip = reserved;
        let mut io = None;
        if topology.siblings.is_empty() {
            io = efficiency.pop();
            if io.is_none() {
                skip += 1;
            }
        }
        let mut cpus: Vec<usize> = topology.performance.iter().skip(skip).copied().collect();
        cpus.extend(&efficiency);
        if cpus.is_empty() {
            // A machine with nothing to spare still computes its misses.
            return Self::unpinned(1);
        }
        let mut free: Vec<usize> = topology.performance.iter().take(skip).copied().collect();
        free.extend(&topology.siblings);
        free.extend(io);
        free.sort_unstable();
        Self { free, ..Self::pinned(&cpus) }
    }

    /// The placement [`Placement::for_machine`] gives, with exactly `workers`
    /// workers: fewer keep the performance cores first, more add the
    /// reserved performance cores, then the other CPUs the default leaves
    /// free. It fails when `workers` is zero or beyond the logical CPUs this
    /// process may run on.
    pub fn for_machine_workers(
        topology: &Topology,
        reserved: usize,
        workers: usize,
    ) -> Result<Self, CpuError> {
        if workers == 0 {
            return Err(CpuError::Job("at least one worker is needed".into()));
        }
        let mut available: Vec<usize> = topology
            .performance
            .iter()
            .chain(&topology.siblings)
            .chain(&topology.efficiency)
            .copied()
            .collect();
        available.sort_unstable();
        if available.is_empty() {
            return if workers == 1 {
                Ok(Self::unpinned(1))
            } else {
                Err(CpuError::Job("the machine reported no logical CPUs".into()))
            };
        }
        if workers > available.len() {
            return Err(CpuError::Job(format!(
                "{workers} workers for {} logical CPUs",
                available.len()
            )));
        }
        let base = Self::for_machine(topology, reserved);
        let mut cpus = base.cpus;
        if cpus.iter().all(Option::is_none) {
            // The default leaves none pinned (a machine too small to spare a
            // core) or none were allowed: let the scheduler place them.
            return Ok(Self::unpinned(workers));
        }
        if cpus.len() > workers {
            cpus.truncate(workers);
        } else if cpus.len() < workers {
            let rank = |cpu: usize| {
                if topology.performance.contains(&cpu) {
                    0
                } else if topology.efficiency.contains(&cpu) {
                    1
                } else {
                    2
                }
            };
            let used: Vec<usize> = cpus.iter().flatten().copied().collect();
            let mut extra: Vec<usize> =
                base.free.iter().copied().filter(|cpu| !used.contains(cpu)).collect();
            extra.sort_by_key(|cpu| (rank(*cpu), *cpu));
            for cpu in extra {
                if cpus.len() >= workers {
                    break;
                }
                cpus.push(Some(cpu));
            }
        }
        let used: Vec<usize> = cpus.iter().flatten().copied().collect();
        let free: Vec<usize> = available.into_iter().filter(|cpu| !used.contains(cpu)).collect();
        Ok(Self { cpus, free })
    }
}

struct Shared {
    queue: Mutex<VecDeque<Arc<LayerJob>>>,
    /// Jobs in the queue: lets an idle worker look without the lock.
    queued: AtomicUsize,
    stop: AtomicBool,
    sleepers: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
    spin: Duration,
    /// What each worker measured of its core when it started.
    speeds: Mutex<Vec<ThreadSpeed>>,
    team: std::sync::OnceLock<Team>,
}

impl Shared {
    /// The oldest job that still has tasks to claim.
    fn take(&self) -> Option<Arc<LayerJob>> {
        if self.queued.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let mut queue = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        while queue.front().is_some_and(|job| job.is_claimed()) {
            queue.pop_front();
            self.queued.fetch_sub(1, Ordering::SeqCst);
        }
        queue.front().cloned()
    }

    fn worker(&self, cpu: Option<usize>, vector: bool) {
        if let Some(cpu) = cpu {
            // SAFETY: an all-zero set is valid, `cpu` is below the set's
            // size (checked when the pool was built), and the call reads
            // the set only. A refusal leaves the thread unbound, which is
            // slower and not wrong.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cpu, &mut set);
                libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
            }
        }
        // On its core now: how fast it is there.
        let speed = thread_speed(vector);
        self.speeds.lock().unwrap_or_else(PoisonError::into_inner).push(speed);
        let mut idle_since = Instant::now();
        let mut spins = 0u32;
        while !self.stop.load(Ordering::Relaxed) {
            if let Some(job) = self.take() {
                job.work_in(self.team.get());
                idle_since = Instant::now();
                spins = 0;
                continue;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(256) || idle_since.elapsed() < self.spin {
                continue;
            }
            // Asleep until a job is posted. The count of sleepers goes up
            // before the queue is looked at once more, and a poster looks at
            // the count after it has queued, so one of the two sees the other.
            let guard = self.sleep.lock().unwrap_or_else(PoisonError::into_inner);
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            if self.queued.load(Ordering::SeqCst) == 0 && !self.stop.load(Ordering::SeqCst) {
                drop(self.wake.wait(guard).unwrap_or_else(PoisonError::into_inner));
            }
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
            idle_since = Instant::now();
        }
    }
}

/// The worker threads of the CPU's share of the experts.
pub struct CpuPool {
    features: Features,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    free: Vec<usize>,
}

impl std::fmt::Debug for CpuPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuPool").field("workers", &self.threads.len()).finish_non_exhaustive()
    }
}

impl CpuPool {
    /// Starts a worker per entry of `placement`. An idle worker spins for
    /// `spin` before it sleeps. What the CPU has is asked here
    /// ([`Features::detect`]), once for the pool's jobs.
    pub fn new(placement: &Placement, spin: Duration) -> Result<Self, CpuError> {
        let features = Features::detect();
        if let Some(cpu) =
            placement.cpus.iter().flatten().find(|c| **c >= libc::CPU_SETSIZE as usize)
        {
            return Err(CpuError::Job(format!("no logical CPU {cpu}")));
        }
        // The tables are built here, not by the first job.
        super::tables::tables();
        let shared = Arc::new(Shared {
            queue: Mutex::new(VecDeque::new()),
            queued: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
            spin,
            speeds: Mutex::new(Vec::new()),
            team: std::sync::OnceLock::new(),
        });
        let mut threads = Vec::with_capacity(placement.cpus.len());
        let started: Result<(), CpuError> = (|| {
            for (n, cpu) in placement.cpus.iter().copied().enumerate() {
                let shared = Arc::clone(&shared);
                let vector = features.vector;
                let thread = std::thread::Builder::new()
                    .name(format!("ares-expert-{n}"))
                    .spawn(move || shared.worker(cpu, vector))
                    .map_err(|e| CpuError::Job(format!("cannot start a worker: {e}")))?;
                threads.push(thread);
            }
            // Every worker measures its core first (a few milliseconds); the
            // team is what they found together.
            let started = Instant::now();
            loop {
                let speeds = shared.speeds.lock().unwrap_or_else(PoisonError::into_inner);
                if speeds.len() == threads.len() {
                    let _ = shared.team.set(Team::of(&speeds));
                    return Ok(());
                }
                drop(speeds);
                if started.elapsed() > Duration::from_secs(10) {
                    return Err(CpuError::Job("the workers did not start".into()));
                }
                std::thread::sleep(Duration::from_micros(200));
            }
        })();
        if let Err(error) = started {
            shared.stop.store(true, Ordering::SeqCst);
            {
                let _guard = shared.sleep.lock().unwrap_or_else(PoisonError::into_inner);
                shared.wake.notify_all();
            }
            for thread in threads.drain(..) {
                let _ = thread.join();
            }
            return Err(error);
        }
        Ok(Self { features, shared, threads, free: placement.free.clone() })
    }

    /// For each worker, in no particular order: per gate type with a kernel
    /// of its own (IQ2_S, IQ2_XXS, IQ1_M, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q2_0) whether it fetches
    /// codebook entries by a gather, and the nanoseconds 32 hidden values of
    /// one row take it.
    pub fn speeds(&self) -> Vec<([bool; MEASURED], [u32; MEASURED])> {
        let speeds = self.shared.speeds.lock().unwrap_or_else(PoisonError::into_inner);
        speeds.iter().map(|s| (s.gather, s.tile_ns)).collect()
    }

    /// What the CPU has beyond the floor: what a job for this pool is made with.
    pub fn features(&self) -> Features {
        self.features
    }

    /// The number of workers.
    pub fn workers(&self) -> usize {
        self.threads.len()
    }

    /// The logical CPUs the placement left free of workers, for the I/O
    /// threads ([`Placement::free`]; empty when it set none aside).
    pub fn free_cpus(&self) -> &[usize] {
        &self.free
    }

    /// Hands `job` to the workers. The caller follows it with
    /// [`LayerJob::is_done`]; it may also call [`LayerJob::work`] itself.
    pub fn submit(&self, job: Arc<LayerJob>) {
        if job.is_claimed() {
            return;
        }
        {
            let mut queue = self.shared.queue.lock().unwrap_or_else(PoisonError::into_inner);
            queue.push_back(job);
            self.shared.queued.fetch_add(1, Ordering::SeqCst);
        }
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.sleep.lock().unwrap_or_else(PoisonError::into_inner);
            self.shared.wake.notify_all();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep.lock().unwrap_or_else(PoisonError::into_inner);
            self.shared.wake.notify_all();
        }
        for thread in self.threads.drain(..) {
            // A worker that panicked has nothing left to clean up.
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_cpu_lists() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert!(parse_cpu_list("").is_empty());
    }

    #[test]
    fn sorts_cores_by_kind() {
        // Two performance cores of two threads each and two efficiency
        // cores, of which the process may not use CPU 5.
        let threads = |cpu: usize| match cpu {
            0 | 1 => vec![0, 1],
            2 | 3 => vec![2, 3],
            other => vec![other],
        };
        let topology = Topology::from_lists(&[0, 1, 2, 3, 4], &[4, 5], threads);
        assert_eq!(topology.performance, vec![0, 2]);
        assert_eq!(topology.siblings, vec![1, 3]);
        assert_eq!(topology.efficiency, vec![4]);
        // The first thread of a core is not allowed: the second stands for it.
        let topology = Topology::from_lists(&[1, 2, 3], &[], threads);
        assert_eq!(topology.performance, vec![1, 2]);
        assert_eq!(topology.siblings, vec![3]);
        // One core is the conductor's; a machine with one core still gets a worker.
        let placement = Placement::for_machine(&topology, 1);
        assert_eq!(placement.cpus, vec![Some(2)]);
        assert_eq!(placement.free, vec![1, 3]);
        assert_eq!(Placement::for_machine(&topology, 2), Placement::unpinned(1));
        let hybrid = Topology::from_lists(&[0, 1, 2, 3, 4], &[4, 5], threads);
        let placement = Placement::for_machine(&hybrid, 1);
        assert_eq!(placement.cpus, vec![Some(2), Some(4)]);
        assert_eq!(placement.free, vec![0, 1, 3]);
    }

    #[test]
    fn a_cpu_without_second_threads_leaves_a_core_to_the_io_threads() {
        // Four performance and four efficiency cores of one thread each: the
        // last efficiency core is the I/O threads'.
        let one = |cpu: usize| vec![cpu];
        let hybrid = Topology::from_lists(&[0, 1, 2, 3, 4, 5, 6, 7], &[4, 5, 6, 7], one);
        assert!(hybrid.siblings.is_empty());
        let placement = Placement::for_machine(&hybrid, 2);
        let workers: Vec<usize> = placement.cpus.iter().flatten().copied().collect();
        assert_eq!(workers, vec![2, 3, 4, 5, 6]);
        assert_eq!(placement.free, vec![0, 1, 7]);
        // Without efficiency cores a performance core more stays free.
        let uniform = Topology::from_lists(&[0, 1, 2, 3], &[], one);
        let placement = Placement::for_machine(&uniform, 1);
        assert_eq!(placement.cpus, vec![Some(2), Some(3)]);
        assert_eq!(placement.free, vec![0, 1]);
        // Two cores and one of them reserved: nothing to bind.
        let small = Topology::from_lists(&[0, 1], &[], one);
        assert_eq!(Placement::for_machine(&small, 1), Placement::unpinned(1));
    }

    #[test]
    fn an_explicit_worker_count_replaces_the_placement_count() {
        let threads = |cpu: usize| vec![cpu % 8, cpu % 8 + 8];
        let ryzen = Topology::from_lists(&(0..16).collect::<Vec<_>>(), &[], threads);
        let default = Placement::for_machine(&ryzen, 1);
        assert_eq!(default.cpus.len(), 7);
        let seven = Placement::for_machine_workers(&ryzen, 1, 7).expect("seven workers");
        assert_eq!(seven, default);
        let six = Placement::for_machine_workers(&ryzen, 1, 6).expect("six workers");
        let mut workers: Vec<usize> = six.cpus.iter().flatten().copied().collect();
        workers.sort_unstable();
        assert_eq!(workers, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(six.free.len(), 10);
        let eight = Placement::for_machine_workers(&ryzen, 1, 8).expect("eight workers");
        let mut workers: Vec<usize> = eight.cpus.iter().flatten().copied().collect();
        workers.sort_unstable();
        assert_eq!(workers, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(eight.free, vec![8, 9, 10, 11, 12, 13, 14, 15]);
        assert!(Placement::for_machine_workers(&ryzen, 1, 0).is_err());
        assert!(Placement::for_machine_workers(&ryzen, 1, 17).is_err());
    }
}
