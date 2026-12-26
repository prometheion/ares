//! The step profile of a device (#134): what a device thread's steps took on the host and,
//! where the backend measures it (Vulkan, `ares_vulkan::WorkProfile`), what their commands took
//! on the device and how long the device sat between them, logged as one line every so many
//! steps.

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use ares_gpu::WorkProfile;

/// Where and how often the device threads log their step profile ([`crate::GpuConfig`]).
#[derive(Clone)]
pub struct ProfileLog {
    /// The steps of a line: each line covers this many steps of its device.
    pub steps: u32,
    /// The kernels named in a line, the longest first.
    pub top: usize,
    /// Takes each line.
    pub log: Arc<dyn Fn(String) + Send + Sync>,
}

impl fmt::Debug for ProfileLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProfileLog").field("steps", &self.steps).field("top", &self.top).finish()
    }
}

/// The host's side of one step of a device thread, for [`StepProfile::add`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepTimes {
    /// When the device thread began the step, and whether the engine was idle before it.
    pub start: Instant,
    pub after_idle: bool,
    pub rows: u32,
    /// The device thread's time recording the upload of the record and the page tables'
    /// changes, then the model's and the sampler's commands, and waiting for the device.
    pub upload_ns: u64,
    pub enqueue_ns: u64,
    pub wait_ns: u64,
    /// The conductor's time from the end of the step before to this one's dispatch.
    pub conductor_ns: u64,
}

/// What one device thread has measured since its last line.
#[derive(Debug)]
pub(crate) struct StepProfile {
    config: ProfileLog,
    /// The device, as the lines name it.
    device: String,
    steps: u64,
    rows: u64,
    /// The host's time from the start of one step to the start of the next, over the steps
    /// that followed another without the engine being idle in between.
    interval_ns: u64,
    intervals: u64,
    /// The device thread's time in a step: recording it (the upload of the record and the
    /// page tables' changes, then the model's and the sampler's commands), and waiting for the
    /// device.
    upload_ns: u64,
    enqueue_ns: u64,
    wait_ns: u64,
    /// The conductor's time between steps (its record of the next step and its bookkeeping),
    /// over the steps that followed another.
    conductor_ns: u64,
    work: WorkProfile,
    /// Whether the backend measured the device's side.
    measured: bool,
    last_start: Option<Instant>,
}

impl StepProfile {
    pub(crate) fn new(config: ProfileLog, device: String) -> Self {
        Self {
            config,
            device,
            steps: 0,
            rows: 0,
            interval_ns: 0,
            intervals: 0,
            upload_ns: 0,
            enqueue_ns: 0,
            wait_ns: 0,
            conductor_ns: 0,
            work: WorkProfile::default(),
            measured: false,
            last_start: None,
        }
    }

    /// Adds a step: the host's times of it, and what the device measured, if it did. Logs a
    /// line when the steps of one are together, with what the model says of them behind it
    /// (`note`, asked with their number).
    pub(crate) fn add(
        &mut self,
        step: &StepTimes,
        work: Option<WorkProfile>,
        note: impl FnOnce(u32) -> Option<String>,
    ) {
        let after_idle = step.after_idle;
        if let Some(last) = self.last_start
            && !after_idle
        {
            self.interval_ns += step.start.duration_since(last).as_nanos() as u64;
            self.intervals += 1;
            self.conductor_ns += step.conductor_ns;
        }
        let start = step.start;
        self.last_start = Some(start);
        self.steps += 1;
        self.rows += u64::from(step.rows);
        self.upload_ns += step.upload_ns;
        self.enqueue_ns += step.enqueue_ns;
        self.wait_ns += step.wait_ns;
        if let Some(mut work) = work {
            // The device's time before a step that followed an idle engine was the engine's
            // wait for a request, not the host's.
            if after_idle {
                work.before_ns = None;
            }
            self.work.add(&work);
            self.measured = true;
        }
        if self.steps >= u64::from(self.config.steps.max(1)) {
            let mut line = self.line();
            if let Some(note) = note(self.steps as u32) {
                line.push_str("; ");
                line.push_str(&note);
            }
            (self.config.log)(line);
            *self = Self::new(self.config.clone(), std::mem::take(&mut self.device));
            // The next line's intervals start at this step.
            self.last_start = Some(start);
        }
    }

    /// The line of the steps so far.
    pub(crate) fn line(&self) -> String {
        let steps = self.steps.max(1);
        let ms = |ns: u64| ns as f64 / steps as f64 / 1e6;
        let mut line = format!(
            "step profile of {}: {} steps of {:.1} rows",
            self.device,
            self.steps,
            self.rows as f64 / steps as f64
        );
        if self.intervals > 0 {
            line.push_str(&format!(
                ", one every {:.2} ms",
                self.interval_ns as f64 / self.intervals as f64 / 1e6
            ));
        }
        line.push_str(&format!(
            "; host {:.2} ms recording and {:.2} ms waiting a step (recording: {:.2} ms the \
             record and the page tables, {:.2} ms the model and the sampler)",
            ms(self.upload_ns + self.enqueue_ns),
            ms(self.wait_ns),
            ms(self.upload_ns),
            ms(self.enqueue_ns),
        ));
        if self.intervals > 0 {
            line.push_str(&format!(
                ", the conductor {:.2} ms between steps",
                self.conductor_ns as f64 / self.intervals as f64 / 1e6
            ));
        }
        if self.measured {
            line.push_str("; ");
            line.push_str(&self.work.summary(self.steps, self.config.top));
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;

    #[test]
    fn a_line_is_logged_every_so_many_steps_with_the_numbers_per_step() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = lines.clone();
        let config = ProfileLog {
            steps: 2,
            top: 3,
            log: Arc::new(move |line| sink.lock().unwrap().push(line)),
        };
        let mut profile = StepProfile::new(config, "device 0".into());
        let t0 = Instant::now();
        let work = WorkProfile { dispatches: 10, busy_ns: 2e6, ..WorkProfile::default() };
        let step =
            |at: u64, after_idle, rows, upload_ns, enqueue_ns, wait_ns, conductor_ns| StepTimes {
                start: t0 + Duration::from_millis(at),
                after_idle,
                rows,
                upload_ns,
                enqueue_ns,
                wait_ns,
                conductor_ns,
            };
        // The conductor's time before a step after an idle engine is no time between steps.
        profile.add(
            &step(0, true, 1, 250_000, 750_000, 3_000_000, 9_000_000),
            Some(work.clone()),
            |_| None,
        );
        assert!(lines.lock().unwrap().is_empty());
        profile.add(
            &step(5, false, 3, 250_000, 750_000, 1_000_000, 500_000),
            Some(work),
            |steps| Some(format!("the model on {steps} steps")),
        );
        let logged = lines.lock().unwrap().clone();
        assert_eq!(logged.len(), 1);
        let line = &logged[0];
        assert!(line.starts_with("step profile of device 0: 2 steps of 2.0 rows"), "{line}");
        assert!(line.contains("one every 5.00 ms"), "{line}");
        assert!(
            line.contains(
                "host 1.00 ms recording and 2.00 ms waiting a step (recording: 0.25 ms the record \
                 and the page tables, 0.75 ms the model and the sampler), the conductor 0.50 ms \
                 between steps"
            ),
            "{line}"
        );
        assert!(line.contains("device 2.00 ms a step: commands 2.00 ms (10.0 a step"), "{line}");
        assert!(line.ends_with("; the model on 2 steps"), "{line}");
        // The next line starts afresh, its first interval from the step that ended the last.
        profile.add(&step(9, false, 1, 0, 0, 0, 0), None, |_| None);
        assert!(profile.line().contains("1 steps of 1.0 rows, one every 4.00 ms"));
        assert!(!profile.line().contains("commands"), "{}", profile.line());
    }
}
