//! What an engine has done so far, for whoever monitors it.

use serde::{Deserialize, Serialize};

/// What a model whose experts do not all fit in VRAM counted since the
/// engine started: how the experts the routers picked were found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertStats {
    /// Experts the routers picked (one per layer and distinct expert of a
    /// step), and how many of them were in a VRAM slot when the router's
    /// record reached the host.
    pub picks: u64,
    pub hits: u64,
    /// The misses, by where the expert's bytes were: in the RAM tier, only in
    /// the file, or already on their way.
    pub from_ram: u64,
    pub from_disk: u64,
    pub on_their_way: u64,
    /// Experts the CPU computed instead of the device, and experts uploaded
    /// to a VRAM slot.
    pub cpu_experts: u64,
    pub uploads: u64,
    /// Misses the devices read where they lie in the RAM tier.
    pub read_in_place: u64,
    /// Bytes read from the model file for experts.
    pub read_bytes: u64,
    /// Experts read from the model file (each its matrices, one read of the drive each),
    /// all kinds together: reads a step waited for, guesses, reads ahead and the reads of
    /// wide steps into staging.
    pub reads: u64,
    /// Of them, the reads into the RAM tier that a step of up to eight rows waited for, and
    /// the microseconds those took from their start to the bytes being in RAM, summed over
    /// the reads (a wide step's reads into staging are not among them).
    pub demand_reads: u64,
    pub demand_read_us: u64,
    /// Microseconds layers waited for what they missed, summed over layers; and the same of
    /// the steps of up to eight rows by what a layer waited for last: the CPU's sums of
    /// experts in RAM, an upload from the RAM tier, an expert read from the file, one that
    /// was on its way already.
    pub wait_us: u64,
    pub wait_last_us: [u64; 4],
    /// The read-ahead of predicted picks: experts the routers of later layers, applied
    /// early, named for a layer before its own router ran, and of them those it picked;
    /// reads of predicted experts that no tier held, started before the layer's router,
    /// and their bytes; of those, the experts the router picked and those it did not.
    pub predicted: u64,
    pub predicted_picked: u64,
    pub ahead_reads: u64,
    pub ahead_read_bytes: u64,
    pub ahead_used: u64,
    pub ahead_wasted: u64,
    /// Bytes of page-locked RAM the tier of experts holds.
    pub ram_tier_bytes: u64,
    /// Experts in VRAM slots now, and in the RAM tier (copies of experts that
    /// VRAM holds among them), over the model's layers.
    pub vram_experts: u64,
    pub ram_experts: u64,
    /// Experts that neither VRAM nor the RAM tier holds now, over the model's layers: a pick
    /// of one reads the drive.
    pub outside_experts: u64,
    /// The experts the model has over its layers (layers times experts of a layer), what
    /// `vram_experts` and `ram_experts` are shares of; 0 for a model without experts.
    pub total_experts: u64,
    /// Experts a wide step read from the file that were kept in the RAM tier afterwards
    /// (each a copy out of staging), and experts that took a VRAM slot from their transit
    /// slot.
    pub transit_admitted: u64,
    pub transit_adopted: u64,
    /// Guesses of wide steps that the RAM tier held and that went up into transit slots
    /// before their layer's record, and of them those it named.
    pub transit_guess_uploads: u64,
    pub transit_guess_uploads_used: u64,
}

/// What one drive gave a model while it ran, counted since the engine started: one entry for
/// each of the two kinds of reads on each drive, as each kind has a queue of its own.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveReads {
    /// The system's name of the drive (`nvme0n1`).
    pub drive: String,
    /// What was read: `experts`, or `ngram` for the rows of the n-gram table.
    pub reads: String,
    /// The bytes the drive gave, and the chunks it gave them in.
    pub bytes: u64,
    pub chunks: u64,
    /// Nanoseconds in which at least one chunk was asked of the drive.
    pub busy_ns: u64,
    /// The chunks of reads a step waited for, and the nanoseconds from when each was asked of
    /// the drive to when it was there, summed over them.
    pub demand_chunks: u64,
    pub demand_ns: u64,
    /// Files on the drive that stopped giving reads and are read from another copy since.
    pub files_dropped: u64,
}

impl DriveReads {
    /// What was counted after `earlier`, of counts that only grow.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            drive: self.drive.clone(),
            reads: self.reads.clone(),
            bytes: self.bytes.saturating_sub(earlier.bytes),
            chunks: self.chunks.saturating_sub(earlier.chunks),
            busy_ns: self.busy_ns.saturating_sub(earlier.busy_ns),
            demand_chunks: self.demand_chunks.saturating_sub(earlier.demand_chunks),
            demand_ns: self.demand_ns.saturating_sub(earlier.demand_ns),
            files_dropped: self.files_dropped.saturating_sub(earlier.files_dropped),
        }
    }
}

/// A copy of a file of the model on another drive that the engine makes itself (#542).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCopy {
    /// The system's name of the drive, and the name of the file there.
    pub drive: String,
    pub file: String,
    /// The bytes the copy is to hold, and those of them that are read from it now.
    pub wanted: u64,
    pub ready: u64,
}

/// How the experts the routers picked were found, counted over steps: the model's counts since
/// the engine started ([`ExpertStats`] has them with the rest), or a request's, which are those
/// of the steps it ran in. A step's experts serve all of its rows, so requests that ran in one
/// step each count all of that step's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertCounts {
    /// Experts the routers picked, and of them those in a VRAM slot.
    pub picks: u64,
    pub hits: u64,
    /// The misses, by where the expert's bytes were: in the RAM tier, only in the file, or
    /// already on their way.
    pub from_ram: u64,
    pub from_disk: u64,
    pub on_their_way: u64,
    /// Microseconds layers waited for what they missed, summed over layers.
    pub wait_us: u64,
}

impl ExpertCounts {
    /// What was counted after `earlier`, of counts that only grow.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            picks: self.picks.saturating_sub(earlier.picks),
            hits: self.hits.saturating_sub(earlier.hits),
            from_ram: self.from_ram.saturating_sub(earlier.from_ram),
            from_disk: self.from_disk.saturating_sub(earlier.from_disk),
            on_their_way: self.on_their_way.saturating_sub(earlier.on_their_way),
            wait_us: self.wait_us.saturating_sub(earlier.wait_us),
        }
    }
}

impl std::ops::AddAssign for ExpertCounts {
    fn add_assign(&mut self, other: Self) {
        self.picks += other.picks;
        self.hits += other.hits;
        self.from_ram += other.from_ram;
        self.from_disk += other.from_disk;
        self.on_their_way += other.on_their_way;
        self.wait_us += other.wait_us;
    }
}

/// What the level of the prompt cache on SSD has done since the engine
/// started, and what it holds; all zero for an engine without one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsdStats {
    /// Pages and checkpoints written, the bytes they take on the drive, and
    /// the nanoseconds the writer spent writing and syncing them.
    pub pages_written: u64,
    pub checkpoints_written: u64,
    pub bytes_written: u64,
    pub write_ns: u64,
    /// Pages and checkpoints read back, their bytes, and the nanoseconds the
    /// readers spent on them, summed over the readers.
    pub pages_read: u64,
    pub checkpoints_read: u64,
    pub bytes_read: u64,
    pub read_ns: u64,
    /// Bytes the model's store takes on the drive now.
    pub store_bytes: u64,
    /// Pages and checkpoints that wait to be written or are being written
    /// now.
    pub pending: u64,
    /// Checkpoints that were due on the drive and were not written: the
    /// writer held every buffer when one had to leave its place, or the
    /// checkpoint was given up (host memory ran short) before the step that
    /// saves it had run.
    pub checkpoints_skipped: u64,
    /// Checkpoints the writer held back while a prompt waited or was
    /// computed, and wrote after it.
    pub checkpoints_held: u64,
    /// Checkpoints brought back from the buffer they were written from,
    /// without a read.
    pub checkpoints_kept: u64,
    /// Bytes written in the last 24 hours and in the hour that runs.
    pub bytes_written_day: u64,
    pub bytes_written_hour: u64,
    /// The bytes it may write in a day (`--cache-write-budget`, 0: no limit), and the pages
    /// and checkpoints it did not write because they were written.
    pub write_budget: u64,
    pub writes_over_budget: u64,
    /// Nanoseconds the step loop, and with it every running request, waited for the writer.
    pub waited_ns: u64,
    /// Pages and checkpoints that were due on the drive and were given up because it does not
    /// keep up with what leaves RAM. The checkpoints are among `checkpoints_skipped`.
    pub pages_behind: u64,
    pub checkpoints_behind: u64,
}

/// What the level of the prompt cache in RAM has done since the engine
/// started, and what it holds; all zero for an engine without one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RamCacheStats {
    /// Pages it holds now, and the bytes of their page-locked buffers (those
    /// that hold nothing at the moment included).
    pub pages: u64,
    pub bytes: u64,
    /// Pages that left the devices and were copied into it.
    pub pages_in: u64,
    /// Pages a prompt took back to the devices from it.
    pub pages_read: u64,
    /// Pages given up without being written although they were worth
    /// keeping: no room in RAM, or no level on SSD below it.
    pub pages_dropped: u64,
}

/// Totals of an engine since it started, and what it holds right now.
///
/// The counts only grow, so the difference of two copies says what happened
/// between them. A front end uses that for the draft counts of a request
/// that ran alone, until the engine reports them per request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStats {
    /// Steps run.
    pub steps: u64,
    /// Prompt tokens computed.
    pub prompt_tokens: u64,
    /// Tokens delivered to requests.
    pub generated_tokens: u64,
    /// Draft tokens that were put to the test in a step.
    pub drafts_proposed: u64,
    /// Draft tokens that turned out to be what the model picks.
    pub drafts_accepted: u64,
    /// Requests that ran to their end.
    pub requests_finished: u64,
    /// Requests that were cancelled, by their client or by a shutdown.
    pub requests_cancelled: u64,
    /// Requests refused for lack of room.
    pub requests_refused: u64,
    /// Times a running request gave way to a request of a better priority
    /// (it comes back when there is room).
    pub requests_outranked: u64,
    /// Requests in a full line refused as overloaded because a request of a
    /// better priority came.
    pub requests_displaced: u64,
    /// Starts of a request from cells the prefix cache held, and the cells
    /// those starts took from it instead of computing them (a request that
    /// gave way and came back counts again).
    pub prefix_hits: u64,
    pub cached_cells: u64,
    /// Rows run again to rebuild recurrent state from cached cells.
    pub replayed_rows: u64,
    /// Checkpoints of recurrent state taken, restored by a start of a request,
    /// and dropped again.
    pub checkpoints_saved: u64,
    pub checkpoints_restored: u64,
    pub checkpoints_dropped: u64,
    /// Pages copied before a sequence wrote into a page that others read.
    pub page_copies: u64,
    /// Pages of decoding sequences that came into VRAM from beyond it, most of them in place of
    /// an idle conversation's.
    pub pages_brought_near: u64,
    /// Sequences running when the copy was made.
    pub sequences: u32,
    /// Requests in line for a sequence when the copy was made.
    pub waiting: u32,
    /// Pages of sequence state that are free.
    pub pages_free: u32,
    /// All pages of sequence state.
    pub pages: u32,
    /// Pages and tails the prefix cache holds.
    pub cached_pages: u32,
    /// Bytes of page-locked RAM held for checkpoints of recurrent state (the
    /// pages of the prompt cache in RAM are in `ram`).
    pub checkpoint_ram: u64,
    /// How the experts were found, for a model that streams them.
    pub experts: ExpertStats,
    /// Nanoseconds the engine's step loop waited while the prompt cache
    /// moved state between the devices and host memory (for RAM and for the
    /// drive alike, counted once).
    #[serde(default)]
    pub cache_transfer_ns: u64,
    /// What the prompt cache did in RAM.
    #[serde(default)]
    pub ram: RamCacheStats,
    /// What the prompt cache did on SSD.
    #[serde(default)]
    pub ssd: SsdStats,
    /// Pieces of steps the devices ran as CUDA graphs, the ones of them that needed an
    /// instance of their own (the rest updated one they kept), and the instantiations that
    /// failed at the first try; summed over the devices.
    #[serde(default)]
    pub graph_pieces: u64,
    #[serde(default)]
    pub graph_instances: u64,
    #[serde(default)]
    pub graph_failures: u64,
    /// The copies in VRAM of the far blocks of K and V the decode steps read, for a model that
    /// keeps K and V beyond VRAM and such copies.
    #[serde(default)]
    pub far_blocks: FarBlockStats,
}

/// What the copies in VRAM of the far blocks of K and V did since the engine started (#318):
/// summed over the attention layers and devices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FarBlockStats {
    /// Blocks of K and V beyond VRAM that the rows of steps read (a block a row reads counted
    /// for every row): `reads = hits + copies + in_place`.
    pub reads: u64,
    /// The reads from a copy in VRAM that was there or that the step made for another row.
    pub hits: u64,
    /// Blocks copied over the link into VRAM (the read that missed counted here).
    pub copies: u64,
    /// Steps of a layer that missed more blocks than the copies had slots for (the rest read
    /// over the link).
    pub short: u64,
    /// The reads of blocks that got no slot, over the link.
    #[serde(default)]
    pub in_place: u64,
}

impl EngineStats {
    /// The draft tokens proposed and accepted between `earlier` and `self`.
    pub fn drafts_since(&self, earlier: &EngineStats) -> (u64, u64) {
        (
            self.drafts_proposed.saturating_sub(earlier.drafts_proposed),
            self.drafts_accepted.saturating_sub(earlier.drafts_accepted),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_difference_of_two_copies_is_what_happened_between_them() {
        let earlier =
            EngineStats { drafts_proposed: 10, drafts_accepted: 7, ..EngineStats::default() };
        let later =
            EngineStats { drafts_proposed: 25, drafts_accepted: 16, ..EngineStats::default() };
        assert_eq!(later.drafts_since(&earlier), (15, 9));
        // Counters that were reset in between give nothing instead of wrapping.
        assert_eq!(earlier.drafts_since(&later), (0, 0));
    }
}
