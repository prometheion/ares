//! A check of one sequence's state that failed inside a step ([`SequenceFault`]): the step
//! went on for every sequence, and only that request ends, with an error and nothing of it in
//! the prompt cache (#291; "When a sequence fails" in `docs/dev/architecture/overview.md`).

use super::*;

impl Conductor {
    /// Takes the faults of the step that has just run and returns those whose request ends
    /// for them, one per slot: the request in the slot when the step ran rows of it, the model
    /// holds its paused step, or it has run rows before. A request that has run none starts
    /// its sequence afresh with its first rows (from cell 0 or a checkpoint), so a fault in its
    /// slot names state it never reads (a pass the model kept for the request that had the
    /// slot before), and an empty slot has nobody to end: such a fault is only counted.
    pub(super) fn faulted(&mut self) -> Vec<SequenceFault> {
        let mut held = Vec::new();
        for fault in std::mem::take(&mut self.output.faults) {
            let in_step = self.parts.iter().any(|p| p.slot == fault.slot);
            let paused = self.paused.is_some_and(|p| p.slot == fault.slot);
            let ran = (self.slots.get(fault.slot as usize).and_then(Option::as_ref))
                .is_some_and(|a| a.computed > 0 || a.replayed > 0 || a.generating());
            if in_step || paused || ran {
                SequenceFault::add_to(&mut held, fault);
            } else {
                self.stats.counters.faults_passed_over += 1;
            }
        }
        held
    }

    /// Ends the requests of `faults` ([`Conductor::faulted`]), each with an error of its own:
    /// nothing of the step is sent to it, its pages go back, a paused step of it is given up
    /// with its loan (the next record says so), and nothing it computed stays in the prompt
    /// cache. The checkpoints taken of its state that no check has passed are given up too
    /// (those for the next record, for the record that ran the step, and for the records
    /// since its last step with rows, a step that only drafted among them): a check found the
    /// sequence somewhere else than the record said, so the state they copied is not the one
    /// their pages name, and the restore that waits for its slot goes
    /// ([`Cache::forget_slot`]). Pages it published before the step stay: their cells were
    /// computed as their tokens say.
    pub(super) fn end_faulted(&mut self, faults: &[SequenceFault]) {
        for fault in faults {
            let slot = fault.slot;
            let Some(a) = self.slots[slot as usize].as_mut() else { continue };
            a.emitted.clear();
            let error = match fault.no_memory {
                true => EngineError::NoMemory(format!(
                    "request {} ended in a step for lack of memory (the engine goes on): {}",
                    a.id, fault.message
                )),
                false => EngineError::Internal(format!(
                    "a check found the state of request {}'s sequence wrong in a step, and the \
                     request ended (the engine goes on): {}",
                    a.id, fault.message
                )),
            };
            let _ = a.sink.send(Event::Error(error));
            let owner = a.owner;
            if let Some(cache) = &mut self.cache {
                self.stats.counters.checkpoints_forgotten +=
                    u64::from(cache.forget_slot(slot, owner));
            }
            match fault.no_memory {
                true => self.stats.counters.requests_no_memory += 1,
                false => self.stats.counters.requests_faulted += 1,
            }
            self.retire_with(slot, FinishReason::Cancelled, false);
        }
    }

    /// The parts of a step that only drafted whose sequence a check found wrong leave the
    /// round, with the places taken for checkpoints inside their rows, and their requests end
    /// ([`Conductor::end_faulted`]).
    pub(super) fn drop_faulted_parts(&mut self, faults: &[SequenceFault]) {
        if faults.is_empty() {
            return;
        }
        let gone = |slot: u32| faults.iter().any(|f| f.slot == slot);
        self.parts.retain(|p| !gone(p.slot));
        let (left, kept): (Vec<_>, Vec<_>) =
            std::mem::take(&mut self.inner).into_iter().partition(|save| gone(save.slot));
        self.inner = kept;
        self.release_inner(left);
        self.inner_due.retain(|(slot, _)| !gone(*slot));
        self.end_faulted(faults);
        // Ending a decision's part retires every sibling of the decision too.
        self.prune_retired_parts();
    }
}
