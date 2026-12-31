//! When the prompt cache's conversations are weighed against the tier of experts, and what the
//! conductor knows for it: the steps that have run, how many the prompts that are read now still
//! take, and what reading a row of a prompt takes ([`crate::cache::Cache::weigh`]).

use super::{Conductor, PartKind};
use crate::cache::{Cache, Running, Steps};

/// The rows of prompts after which what was measured before counts half.
const RECENT_ROWS: f64 = 65_536.0;

/// What the last steps that read prompts took, and their rows.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PromptPace {
    seconds: f64,
    rows: f64,
}

impl PromptPace {
    fn add(&mut self, seconds: f64, rows: u32) {
        self.seconds += seconds;
        self.rows += f64::from(rows);
        if self.rows > 2.0 * RECENT_ROWS {
            (self.seconds, self.rows) = (self.seconds / 2.0, self.rows / 2.0);
        }
    }

    /// Seconds a row takes.
    fn a_row(self) -> f64 {
        if self.rows > 0.0 { self.seconds / self.rows } else { 0.0 }
    }
}

impl Conductor {
    /// Counts the time of a step of `step_ms` that read a prompt. The rows of one that the model
    /// paused count when it is whole.
    pub(super) fn tally_prompt_pace(&mut self, step_ms: f64) {
        let read = self.parts.iter().filter(|p| matches!(p.kind, PartKind::Prefill { .. }));
        let rows: u32 = read.map(|part| part.rows).sum();
        if rows > 0 {
            self.prompt_pace.add(step_ms / 1e3, if self.output.paused { 0 } else { rows });
        }
    }

    /// Weighs the prompt cache against the experts, where a request has started or ended or many
    /// steps have run since the last time. Between steps, before the cache gives anything up.
    pub(super) fn weigh_the_cache(&mut self) {
        let a_row = self.prompt_pace.a_row();
        let due = |cache: &&mut Cache| cache.weighing_is_due(self.step_no) || cache.unpriced(a_row);
        let Some(cache) = self.cache.as_mut().filter(due) else { return };
        let reads = self.slots.iter().flatten().filter(|a| !a.generating());
        let rows: u32 = reads.map(|a| a.prefill_left()).sum();
        let prompts = f64::from(rows) / f64::from(self.max_rows.max(1));
        let running = (self.slots.iter().flatten())
            .filter(|a| a.enters_cache())
            .map(|a| {
                let step_rows = f64::from(self.max_rows.max(1));
                let left = f64::from(a.prefill_left()) / step_rows;
                let said = a.cells.len().saturating_sub(a.prompt_len.into());
                Running {
                    owner: a.owner,
                    reads: a.prefill_left() > 0,
                    away: left + said as f64,
                    step_rows,
                }
            })
            .collect();
        cache.weigh(&self.pool, &Steps { ran: self.step_no, prompts, a_row, running });
    }
}
