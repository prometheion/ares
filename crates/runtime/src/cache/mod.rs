//! The conductor's prefix cache: the index of cached pages, the places of
//! checkpoints of recurrent state, the copies the next step record carries,
//! and the levels below the devices: RAM, then the drive.
//!
//! The conductor decides when to look, publish, capture, restore and evict;
//! this holds what those decisions act on, so that `conductor.rs` keeps to the
//! step loop. A model takes part when [`Model::prefix_cache`] says its device
//! side carries out the record's copies, and keeps pages in RAM and on SSD
//! when it moves them to the host and back ([`Model::durable`]).
//!
//! [`Model::prefix_cache`]: crate::Model::prefix_cache
//! [`Model::durable`]: crate::Model::durable
//!
//! # Checkpoint places
//!
//! A checkpoint is a copy of a slot's recurrent state in one of
//! `capacity` places in RAM; its [`CheckpointId`] is the place. The index
//! decides which of its checkpoints stay ([`PrefixIndex::checkpoint_ranks`]);
//! this frees and reuses the places. A place that a restore of the next record
//! will read is not reused before that record is written, however the index
//! treated its checkpoint meanwhile. A checkpoint hangs on a page of the index
//! or, once that page has left the devices, on the page in RAM: it moves with
//! its page and stays in its place.
//!
//! # The levels
//!
//! A page the index gives up goes into RAM ([`ram`]): it is copied out of the
//! pool before anything writes its page of the pool again
//! ([`Cache::settle_leaving`], which runs before every record and at the start
//! of every transfer). A prompt that finds its start in RAM has it copied back
//! when it arrives, before the step is planned ([`Cache::probe`]); the copy in
//! RAM stays. What leaves RAM goes to the drive when there is a level on SSD
//! and it is worth writing ([`ssd`]), and is dropped otherwise. Nothing is
//! written while RAM holds it, except the coldest of it when RAM is full, so
//! that there is always room for [`RESERVE`] pages; at the end of an engine
//! everything worth writing is written ([`Cache::drain`]).
//!
//! # The allowance
//!
//! The checkpoints and the pages in RAM are the lowest user of the engine's
//! page-locked memory ([`PinnedRam`]): the books say how many bytes they may
//! hold now, and that can be less than the budget the places were counted
//! for, down to nothing. The cache keeps no more than the allowance holds
//! ([`Cache::trim`] gives up what goes for nothing first, then writes what
//! only RAM holds, then the coldest checkpoints), and it tells the books which
//! places are in use, so that the device parts can give the memory of the
//! others back. A place counts as unused only once the record with its last
//! copy has run and its checkpoint has left it for the drive.
//!
//! - **A save that has not run has nothing to write.** A checkpoint that is
//!   given up before the record with its save was written loses that save,
//!   and the level on SSD counts it when it was due there
//!   ([`SsdCounters::states_skipped`]): nothing is read from a place that was
//!   never written.
//! - **A floor.** The cache keeps a few places (for a model with recurrent
//!   state, [`floor_places`]) whatever the allowance says: a checkpoint for
//!   each conversation that can run at once, the newest one and the one its
//!   request resumed from, so that a conversation
//!   that goes on and one that forks from the same history both resume near
//!   its end, and with the level on SSD in use
//!   [`RESERVE`] pages as well: state passes through them on the way to the
//!   drive and back, so a prompt resumes from SSD while the machine has no
//!   room for the cache. That is its floor in the books.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ares_state::{
    Boundary, CachedPage, Chain, ChainHash, CheckpointId, CheckpointPolicy, CheckpointRank,
    Evicted, Owner, PageId, PagePool, PageState, PrefixIndex, PrefixMatch, Priority, Resume,
    Sequence, best_tail,
};
use ares_store::Kind;

use crate::config::RuntimeConfig;
use crate::exec::{Executor, Transfer, TransferKind};
use crate::model::{Durable, FarPages, PrefixCache};
use crate::ram::{ChunkUse, KeptConversation, PinnedRam};
use crate::record::{PageCopy, RecordFull, RecordWriter, StateCopy, StateCopyKind};

/// The checkpoint places the prompt cache keeps whatever the machine and the tier of experts
/// leave it, for a model with recurrent state that runs `slots` sequences at once: a small
/// exception to "the prompt cache gives way first" (the owner, 2026-12-06, #198).
///
/// Without a level on SSD one for each of the sequences, so that agents that take turns each find
/// where their conversation goes on, the newest checkpoint, and the one the request that took it
/// resumed from (the owner, 2026-12-24, #501). With one place the first follow-up of a history took
/// it with its own checkpoints, and every other follow-up replayed all of the history (71 to 85 s
/// after a prompt of 121 316 tokens on the 35B); with two, agents took each other's. With a level
/// on SSD (`drive`) three do: a checkpoint that went comes back from there, and the third place is
/// for the one that does.
pub fn floor_places(slots: u32, drive: bool) -> u32 {
    match drive {
        true => 3,
        false => slots.saturating_add(2),
    }
}

mod anchors;
mod moves;
mod places;
mod ram;
mod spared;
mod ssd;

use anchors::For;
pub(crate) use anchors::Incoming;
pub use ram::RamCounters;

/// The batches of transfers between the devices and host memory that the
/// levels below the devices carried out (to RAM, from it, and through the
/// buffers of the drive), and the nanoseconds the conductor waited for them.
/// One batch can serve both levels; it is counted once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferCounters {
    pub batches: u64,
    pub ns: u64,
}
use ram::{Class, Entry, Held, Item, RamLevel};
pub use ssd::{SsdConfig, SsdCounters, SsdGate, SsdLog};

/// The pages RAM keeps room for at any time: when it is full, the coldest of
/// what only it holds is written ahead, so that this many pages can come in
/// without waiting for the drive. With a level on SSD it is also the floor of
/// pages: what passes through RAM on its way to the drive and back.
pub(crate) const RESERVE: u64 = 16;

/// How often a waiting request asks the drive in all.
const ASKS: u32 = 8;

/// What a look into the index found for a text.
pub(crate) struct Probe {
    pub found: PrefixMatch,
    pub resume: Resume,
    /// The matched whole pages that no sequence holds now: taking them makes
    /// them unavailable for eviction.
    pub idle_full: u32,
    /// Whether the matched tail page is held by no sequence now: taking it
    /// makes it unavailable for eviction, but it is not a whole cached page.
    pub idle_tail: bool,
    /// Pages and tails that came back from RAM for this look.
    pub brought: u32,
    /// Where the prompt is to resume: the checkpoint it restores, or what it waits for.
    pub wants: Option<ChainHash>,
}

/// What an eviction gave up.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Evictions {
    pub pages: u32,
    /// Checkpoints that went with their pages: none while there is RAM
    /// below the devices, where they go with them.
    pub checkpoints: u32,
}

/// What taking a checkpoint came to.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Saved {
    /// A checkpoint was taken: its copy runs with the next record.
    pub taken: bool,
    /// The checkpoints that went to make room for it.
    pub dropped: u32,
}

/// How many of the requests that ended last the conversation kept above the tier of experts is
/// chosen among (#332): an agent's side requests between two turns of its conversation are
/// a handful, and every one of them ages the conversation by one.
const RECENT_ENDS: usize = 64;

/// A request that took part in the cache and ended ([`Cache::ended`]).
struct Ended {
    /// The names of the full pages of its text, the first first, and of its tail.
    pages: Vec<ChainHash>,
    tail: Option<ChainHash>,
    /// Its number among the requests that ended.
    request: u64,
}

/// A page or tail that has left the devices and waits for its copy into RAM,
/// which runs before anything writes its page of the pool again.
struct Leaving {
    page: PageId,
    hash: ChainHash,
    parent: ChainHash,
    depth: u32,
    tail: Option<Vec<u64>>,
    checkpoint: Option<Held>,
    /// The page's text was long enough to be written.
    worth: bool,
}

/// A checkpoint on its way out of its place to the drive.
#[derive(Clone, Copy, Debug)]
struct StateOut {
    place: u32,
    hash: ChainHash,
    parent: ChainHash,
    depth: u32,
    /// It stays in its place and is written ahead; otherwise it has left.
    keep: bool,
    /// Its text is not worth writing yet: it waits in a spare buffer,
    /// unwritten, for a prompt that makes it so ([`Cache::index_state_out`]).
    park: bool,
}

/// The name, parent and number of a checkpoint that was due on the drive and that a prompt
/// took back from the writer: its buffer goes to the writer again ([`Cache::let_go`]).
type Unwritten = (ChainHash, ChainHash, u32);

/// What one transfer of a batch is for.
enum Note {
    /// A page that left the devices, into RAM.
    ToRam(Leaving),
    /// A page or tail from RAM into the transfer's page of the pool, which
    /// enters the index under `owner` with the checkpoint that hangs on it;
    /// `root` is the chain root the run's pages extend (which the model's root
    /// differs from for a LoRA configuration).
    FromRam {
        hash: ChainHash,
        parent: ChainHash,
        owner: Owner,
        root: ChainHash,
    },
    /// A page of the devices on its way to the drive, through a buffer of
    /// RAM: when the engine ends.
    CardsOut {
        hash: ChainHash,
        parent: ChainHash,
        depth: u32,
    },
    /// A checkpoint out of its place, for the drive.
    StateOut(StateOut),
    /// A page and a checkpoint of a run that comes back from the drive.
    PageIn {
        job: u64,
        index: usize,
    },
    StateIn {
        job: u64,
    },
    /// The checkpoint of a run that brings it back alone, for a page or tail
    /// of the index, into the transfer's place.
    StateAlone {
        job: u64,
        /// It was taken back from the writer: it goes there again.
        unwritten: Option<Unwritten>,
    },
}

/// How many of `names`, the pages of a prompt after those the index has, a
/// level below the devices can bring back: the leading ones it has (`has`)
/// that the index does not know.
fn run_of(index: &PrefixIndex, names: &[ChainHash], has: impl Fn(ChainHash) -> bool) -> usize {
    names.iter().take_while(|hash| has(**hash) && index.state(**hash) == PageState::Unknown).count()
}

/// The deepest of the first `run` of `names` whose checkpoint the level has
/// too (`has_state`): for a model with recurrent state a run that comes back
/// ends there, since the pages after it would be replayed row by row, which
/// takes as long as computing them.
fn deepest(
    names: &[ChainHash],
    run: usize,
    has_state: impl Fn(ChainHash) -> bool,
) -> Option<usize> {
    (0..run).rev().find(|i| has_state(names[*i]))
}

/// The pages of a run of `run` pages that comes back after the `have` of
/// `chain` the index has: each page's name, the name of the one before it
/// and its depth.
fn run_pages(chain: &Chain, have: usize, run: usize) -> Vec<(ChainHash, ChainHash, u32)> {
    (0..run)
        .map(|i| (chain.hashes()[have + i], chain.before(have + i), (have + i) as u32 + 1))
        .collect()
}

/// Whether a page of a run that comes back keeps the form it has, at `depth`
/// and `behind` cells before the run's end: the first page and those among
/// the newest cells (the device's settled cells and a page more) do; the
/// others take the one a sequence that went on would have given them.
fn keeps_form(depth: u32, behind: u64, settle: u64, per_page: u64) -> bool {
    depth == 1 || behind <= settle + per_page
}

/// The places given back, in the order they were, and which places those are,
/// so that whether a place is free is one look (#78 review: the cache counted
/// its places in use with a search of this list for every place).
#[derive(Default)]
struct FreePlaces {
    order: Vec<u32>,
    free: Vec<bool>,
}

impl FreePlaces {
    fn contains(&self, place: u32) -> bool {
        self.free.get(place as usize).copied().unwrap_or(false)
    }

    fn push(&mut self, place: u32) {
        debug_assert!(!self.contains(place), "place {place} given back twice");
        if self.free.len() <= place as usize {
            self.free.resize(place as usize + 1, false);
        }
        self.free[place as usize] = true;
        self.order.push(place);
    }

    fn extend(&mut self, places: impl IntoIterator<Item = u32>) {
        for place in places {
            self.push(place);
        }
    }

    /// The place given back last.
    fn pop(&mut self) -> Option<u32> {
        let place = self.order.pop()?;
        self.free[place as usize] = false;
        Some(place)
    }

    /// The place at `at` in the order they were given back.
    fn remove(&mut self, at: usize) -> u32 {
        let place = self.order.remove(at);
        self.free[place as usize] = false;
        place
    }

    /// The places, the first given back first.
    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.order.iter().copied()
    }

    fn len(&self) -> usize {
        self.order.len()
    }
}

/// A save a record carried, until the step that checks the state it copied has run without
/// a fault ([`Cache::write_copies`], [`Cache::forget_slot`]).
#[derive(Clone, Copy, Debug)]
struct Written {
    slot: u32,
    place: u32,
    /// Whose state it copied.
    owner: Owner,
    /// The page or tail it names.
    hash: ChainHash,
    /// A record whose step checks the slot's state carried it or came after it: the next
    /// record that does not resume that step lets it go.
    checked: bool,
}

/// The sequences whose state the step of a record checks ([`Cache::write_copies`]). The checks
/// that name one slot run in a step with rows of it (#291): the n-gram feed's position and the
/// pass loan.
#[derive(Clone, Copy)]
pub(crate) enum Checks<'a> {
    /// A step: whether it has rows of a slot. A step that only drafts has none.
    Step(&'a dyn Fn(u32) -> bool),
    /// The rest of a step that paused: its faults belong to that step, so the saves it
    /// checks wait for its end.
    Resumed,
}

pub(crate) struct Cache {
    pub index: PrefixIndex,
    policy: CheckpointPolicy,
    root: ChainHash,
    cells_per_page: u32,
    /// The model has recurrent state: starts restore it and replay rows.
    recurrent: bool,
    /// The places there are, the next one never used, and the ones given back.
    capacity: u32,
    next_place: u32,
    free_places: FreePlaces,
    /// Places whose checkpoint was dropped while a restore of them waits for
    /// its record.
    deferred: Vec<u32>,
    /// What hangs in each place in use: the name of the page or tail.
    placed: HashMap<u32, ChainHash>,
    /// The books of the page-locked memory the places and the pages in RAM
    /// lie in, and the bytes of one checkpoint on all devices. Without the
    /// executor's books, the pages in RAM are kept in books of their own.
    books: Option<PinnedRam>,
    bytes: u64,
    /// Places that were freed since the last record was written (a copy of
    /// the next record may still use their memory), and places that were
    /// freed before that record, which may have used them: unused once it
    /// has run.
    settling: Vec<u32>,
    ran: Vec<u32>,
    /// The copies for the next record.
    saves: Vec<StateCopy>,
    /// Whose state each save of `saves` copies, by its place.
    save_owners: HashMap<u32, Owner>,
    /// The saves records carried whose state no step has checked yet without a fault: the
    /// checkpoints a fault of their slot's sequence gives up ([`Cache::forget_slot`]). A save
    /// stays until a record after the step with rows of its slot is written: a step that
    /// only drafts checks nothing, and the rest of a paused step belongs to the step.
    written: Vec<Written>,
    /// The places taken for saves inside a step ([`Cache::reserve`]) until the commit names
    /// or frees them: their memory is locked when the step begins, as a save's.
    reserved: Vec<u32>,
    restores: Vec<StateCopy>,
    page_copies: Vec<PageCopy>,
    scratch: Vec<StateCopy>,
    /// Counts what was given up, so that waiting requests can tell their
    /// numbers are out of date.
    pub evictions: u64,
    /// The transfers the levels below the devices carried out.
    transfers: TransferCounters,
    /// What the model offers the levels below the devices.
    durable: Option<Durable>,
    /// The level in RAM, for a model that moves its pages to the host.
    in_ram: Option<RamLevel>,
    /// The level on SSD, when the engine has one and the model can use it,
    /// and why not when it was asked for and is not in use.
    ssd: Option<ssd::Ssd>,
    pub ssd_problem: Option<String>,
    /// Pages that left the devices and wait for their copy into RAM, and
    /// checkpoints that wait for theirs to the drive: before the next record
    /// and before any transfer that writes into the pool or the places.
    leaving: Vec<Leaving>,
    states_out: Vec<StateOut>,
    /// Pages in the index whose text was long enough to be written, and how
    /// far each running sequence has been looked at for that.
    worth: HashSet<ChainHash>,
    /// The checkpoints of the index that are requests' end states
    /// ([`Cache::save_end`]): not written when the index gives them up.
    ends: HashSet<ChainHash>,
    cursors: HashMap<Owner, usize>,
    /// Who took each checkpoint, and what goes on from what, for what a drive
    /// that does not keep up is spared ([`spared`]).
    taken_by: spared::TakenBy,
    follows: spared::Follows,
    /// The next owner of a run brought back from RAM.
    next_import: u64,
    /// The engine ends ([`Cache::drain`]): until when what is due on the drive
    /// waits for the writer.
    draining: Option<Instant>,
    /// Checkpoints whose page left RAM while the engine ends and that still wait
    /// in their places for their turn ([`Cache::drain`]).
    stop_states: HashMap<ChainHash, StateOut>,
    /// The pages the cache keeps in RAM whatever the allowance says, in
    /// bytes: the floor of pages, which checkpoints do not take.
    page_floor: u64,
    /// The checkpoints' part of the floor: [`floor_places`] places as the books lock them
    /// ([`Cache::with_ram`]).
    place_floor: u64,
    /// The checkpoint the newest request resumed from and that request ([`Cache::restore`]): the
    /// floor keeps it while the newest checkpoint is that request's
    /// beside the newest.
    resumed: Option<(Owner, ChainHash)>,
    /// The anchors of the conversations used last, which go last ([`anchors`]).
    anchors: anchors::Anchors,
    /// The pool pages the model keeps in host memory ([`Model::far_pages`]),
    /// and the bytes of host memory that those only the index holds take:
    /// they rank as prompt cache (the owner's rule of 2026-11-22).
    ///
    /// [`Model::far_pages`]: crate::Model::far_pages
    far: Option<FarPages>,
    far_held: u64,
    /// The far pages of the conversation used last, which rank above the tier of experts
    /// (#246): the pool pages on its chain, and of them the bytes that only the index holds
    /// (counted in `far_held` as well, but not in what the cache holds: [`Cache::held`]).
    far_newest: HashSet<PageId>,
    far_newest_at: Option<(u64, usize)>,
    far_kept: u64,
    /// The requests that ended last, the newest last, at most [`RECENT_ENDS`], and how many
    /// have ended in all: the conversation kept above the tier is chosen among them (#332).
    ended: std::collections::VecDeque<Ended>,
    requests: u64,
    /// The checkpoint places of the floor ([`floor_places`]).
    floor: u32,
    /// Far pages whose write to the drive failed: they go for nothing from then on, and are not
    /// tried again.
    far_unwritable: HashSet<ChainHash>,
    /// Far pages wait for the write ahead at the last trim: the conductor comes back soon.
    far_writes_waiting: bool,
    /// The bytes of far pages the trim wants gone and can take only once the drive has them
    /// ([`Cache::write_far_ahead`]).
    far_write_want: u64,
    /// A running request took room from the cache ([`Cache::give_way`]) since the last request
    /// ended (`far_pressed_now`), or before it ended (`far_pressed`): every far page due on the
    /// drive is written ahead, until a whole request ran without taking room.
    far_pressed: bool,
    far_pressed_now: bool,
    /// The cache gives way to running sequences ([`Cache::give_way`]): what
    /// leaves the devices finds no buffer in RAM.
    giving_way: bool,
    /// The checkpoints the cache gives up for running sequences
    /// ([`Cache::give_way`]) go at once: one that finds no buffer for the
    /// drive is not written, instead of waiting for the writer.
    yielding: bool,
}

impl Cache {
    /// The checkpoint places the budget of `config` holds for a model of this
    /// `spec`. The conductor and the device parts both use this number.
    pub(crate) fn places(spec: &PrefixCache, config: &RuntimeConfig) -> u32 {
        u32::try_from(Self::policy(spec, config).capacity()).unwrap_or(u32::MAX)
    }

    /// The checkpoint policy of `config` for a model of this `spec`.
    fn policy(spec: &PrefixCache, config: &RuntimeConfig) -> CheckpointPolicy {
        CheckpointPolicy {
            prompt_interval: config.checkpoint_prompt_interval,
            generation_interval: config.checkpoint_generation_interval,
            boundary_interval: config.checkpoint_boundary_interval,
            ..CheckpointPolicy::new(config.cells_per_page, spec.bytes(), config.cache_ram)
        }
    }

    /// `durable` is what the model offers the levels below the devices: the
    /// level in RAM is in use when the model offers it, the level on SSD when
    /// `config` names a directory too.
    pub(crate) fn new(
        model_name: &str,
        spec: &PrefixCache,
        durable: Option<&Durable>,
        config: &RuntimeConfig,
    ) -> Self {
        let cells_per_page = config.cells_per_page;
        let recurrent = spec.bytes() > 0;
        let (ssd, ssd_problem) = match (&config.ssd, durable) {
            (Some(at), Some(durable)) => {
                match ssd::Ssd::open(at, durable, cells_per_page, recurrent) {
                    Ok(ssd) => (Some(ssd), None),
                    Err(why) => (None, Some(why)),
                }
            }
            (Some(_), None) => (None, Some("this model keeps no state on SSD".to_owned())),
            (None, _) => (None, None),
        };
        // What is on SSD is found by the names of its pages, so they start
        // from what the store's fingerprint covers and not from a name that
        // the operator may change.
        let root = match (&ssd, durable) {
            (Some(_), Some(durable)) => {
                ChainHash::root(&ssd::Ssd::fingerprint(durable, cells_per_page).bytes())
            }
            _ => ChainHash::root(model_name.as_bytes()),
        };
        let policy = Self::policy(spec, config);
        let index = match spec.tails_per_slot {
            Some(per_slot) => {
                PrefixIndex::new().with_tail_limit(per_slot as usize * config.max_slots as usize)
            }
            None => PrefixIndex::new(),
        };
        let capacity = u32::try_from(policy.capacity()).unwrap_or(u32::MAX);
        Self {
            index,
            root,
            cells_per_page,
            recurrent,
            durable: durable.cloned(),
            in_ram: None,
            ssd,
            ssd_problem,
            leaving: Vec::new(),
            states_out: Vec::new(),
            worth: HashSet::new(),
            ends: HashSet::new(),
            cursors: HashMap::new(),
            taken_by: spared::TakenBy::default(),
            follows: spared::Follows::default(),
            next_import: 0,
            draining: None,
            stop_states: HashMap::new(),
            page_floor: 0,
            place_floor: 0,
            resumed: None,
            anchors: anchors::Anchors::new(config.max_slots),
            capacity,
            policy,
            next_place: 0,
            free_places: FreePlaces::default(),
            deferred: Vec::new(),
            placed: HashMap::new(),
            books: None,
            bytes: spec.bytes(),
            settling: Vec::new(),
            ran: Vec::new(),
            saves: Vec::new(),
            save_owners: HashMap::new(),
            written: Vec::new(),
            reserved: Vec::new(),
            restores: Vec::new(),
            page_copies: Vec::new(),
            scratch: Vec::new(),
            evictions: 0,
            transfers: TransferCounters::default(),
            far: None,
            far_held: 0,
            far_newest: HashSet::new(),
            far_newest_at: None,
            far_kept: 0,
            ended: std::collections::VecDeque::new(),
            requests: 0,
            floor: floor_places(config.max_slots, config.ssd.is_some() && durable.is_some()),
            far_unwritable: HashSet::new(),
            far_writes_waiting: false,
            far_write_want: 0,
            far_pressed: false,
            far_pressed_now: false,
            giving_way: false,
            yielding: false,
        }
    }

    /// The model keeps the pool pages from `far.first` on in host memory:
    /// those only the index holds count as the prompt cache's and leave the
    /// devices first when it must give memory back ([`Cache::trim`]). None of
    /// them is part of the cache's floor: the tier of experts outranks them
    /// (#200), and a conversation whose far pages went reads its history again,
    /// or from the drive with `--cache`.
    pub(crate) fn with_far(mut self, far: Option<FarPages>) -> Self {
        self.far = far;
        self
    }

    /// Prompts are read in pieces of `rows` rows: a piece that ends this
    /// close before a message boundary takes the boundary's checkpoint where
    /// it ends, and is not cut ([`CheckpointPolicy::boundary_reach`]).
    pub(crate) fn with_reach(mut self, rows: u32) -> Self {
        self.policy.boundary_reach = rows;
        self
    }

    /// The anchor of a prompt is the end of its last message, for a model
    /// whose steps are cut at an anchor either way; one that saves the state
    /// inside its steps keeps the page boundary, which it saves without a
    /// cut ([`CheckpointPolicy::exact_anchor`]).
    pub(crate) fn with_exact_anchor(mut self, exact: bool) -> Self {
        self.policy.exact_anchor = exact;
        self
    }

    /// The engine's RAM books the cache keeps to, if any.
    pub(crate) fn books(&self) -> Option<&PinnedRam> {
        self.books.as_ref()
    }

    /// The places and the pages in RAM lie in the page-locked memory of
    /// `books`: the cache keeps to its allowance and tells them which places
    /// are in use. Without books of the executor's, pages in RAM are booked
    /// in books of their own, as large as the budget. [`floor_places`] places,
    /// for a model with recurrent state, are what the cache keeps whatever the
    /// machine and the tier of experts leave it: without a checkpoint every hit
    /// replays all the rows it found, so a conversation resumes from its last
    /// checkpoint at least, and one that forks from the same history from the
    /// checkpoint it resumed from (#198). With the level on SSD in use,
    /// [`RESERVE`] pages are kept as well: state passes through them to the
    /// drive and back.
    pub(crate) fn with_ram(mut self, books: Option<PinnedRam>) -> Self {
        let through = self.ssd.is_some();
        if let Some(books) = &books {
            books.keep_places(self.floor);
        }
        // The places of the floor as the books lock them: the first ones, which lie in a chunk
        // of their own where places share chunks of locked memory (#78: the one place of the
        // floor lay in a chunk of four, which the books held beyond the allowance of one place;
        // review 1 of #198: the second place locked the chunk of four after place 0).
        let places: Vec<u32> = (0..self.floor_places()).collect();
        let bare = self.bytes * places.len() as u64;
        let place = match (self.recurrent && self.capacity > 0, &books) {
            (false, _) => 0,
            (true, Some(books)) => books.places_held(&places).map_or(bare, |held| held.max(bare)),
            (true, None) => bare,
        };
        self.place_floor = place;
        let pages = match (through, &self.durable) {
            (true, Some(durable)) => SsdConfig::floor_pages(durable),
            _ => 0,
        };
        let want = self.policy.budget_bytes.max(place + pages);
        let books = match (books, &self.durable) {
            (Some(books), _) => Some(books),
            // Pages in RAM need books; checkpoints of an executor that has
            // none lie in memory nobody books.
            (None, Some(_)) => Some(PinnedRam::new(want)),
            (None, None) => None,
        };
        if let Some(books) = &books {
            books.want_cache(want, place, pages);
        }
        self.page_floor = pages;
        if let (Some(durable), Some(books)) = (&self.durable, &books) {
            self.in_ram = Some(RamLevel::new(&durable.page_bytes, books.clone(), through));
        }
        self.books = books;
        self
    }

    /// What the books let the prompt cache hold now, places and pages.
    fn allowance(&self) -> u64 {
        self.books.as_ref().map_or(u64::MAX, PinnedRam::cache_allowance)
    }

    /// The bytes the cache holds in RAM now: the places in use and the
    /// buffers of pages, at least their floor, which is the pages' whether
    /// they use it or not.
    fn held(&self) -> u64 {
        let pages = self.in_ram.as_ref().map_or(0, RamLevel::bytes);
        self.places_held() + pages.max(self.page_floor) + self.far_held - self.far_kept
    }

    /// The bytes of the places in use as the books count them: the chunks of
    /// locked memory they lie in on every device part, a chunk once however
    /// many of its places are in use (#78: the cache counted places and the
    /// books chunks, so a chunk of four stayed locked for the one place of the
    /// floor while the cache believed it held one).
    pub(super) fn places_held(&self) -> u64 {
        let (chunks, count) = self.chunks_in_use();
        self.held_by(chunks.as_ref(), count)
    }

    /// The chunks the places in use lie in, as the books count them, and how
    /// many places are in use.
    pub(super) fn chunks_in_use(&self) -> (Option<ChunkUse>, u64) {
        let count = self.places_in_use().count() as u64;
        let chunks = self.books.as_ref().and_then(|books| books.chunk_use(self.places_in_use()));
        (chunks, count)
    }

    /// The bytes `count` places whose chunks are `chunks` hold as the books
    /// count them, and never less than a place each: a model may book a place
    /// in chunks of a little less than the bytes it names for a checkpoint (or
    /// none on a part), and the cache's budget is in those bytes.
    pub(super) fn held_by(&self, chunks: Option<&ChunkUse>, count: u64) -> u64 {
        let each = count * self.bytes;
        chunks.map_or(each, |chunks| chunks.held().max(each))
    }

    /// What place `place`, not among them, adds to `count` places whose
    /// chunks are `chunks` ([`Cache::held_by`]).
    pub(super) fn adds(&self, chunks: Option<&ChunkUse>, count: u64, place: u32) -> u64 {
        let now = self.held_by(chunks, count);
        let each = (count + 1) * self.bytes;
        let with = chunks.map_or(each, |chunks| (chunks.held() + chunks.adds(place)).max(each));
        with.saturating_sub(now)
    }

    /// Counts the far pages only the index holds and tells the books, and which of them are
    /// the conversation used last: they rank above the tier of experts, so that its next turn
    /// finds its history in the cache (the owner, 2026-12-09, #246). Pages that lead nowhere
    /// ([`Cache::dead_far`]) go first and leave it ([`Cache::evict_dead_far`]).
    fn count_far(&mut self, pool: &PagePool) {
        let Some(far) = self.far else { return };
        let only_index = |page: PageId| pool.refcount(page) == 1 && pool.is_cached(page);
        let cached = (far.first..pool.capacity()).map(PageId).filter(|page| only_index(*page));
        self.far_held = cached.count() as u64 * far.page_bytes;
        // The chain is looked for when the index has been used since (it looks at every page). A
        // page that leads nowhere is no conversation to keep: it goes first ([`Cache::dead_far`]).
        if self.far_newest_at != Some(self.index.version()) {
            self.far_newest_at = Some(self.index.version());
            let dead = self.dead_far(pool);
            let (chain, of) = self.kept_chain(|page| page.0 >= far.first && !dead.contains(&page));
            self.far_newest = chain;
            if let Some(books) = &self.books {
                books.set_kept_conversation(of);
            }
        }
        let kept =
            self.far_newest.iter().filter(|page| page.0 >= far.first && only_index(**page)).count();
        self.far_kept = kept as u64 * far.page_bytes;
        self.tell_far();
    }

    /// A request that took part in the cache ended: the full pages of its text are named by
    /// `pages`, its last, partly used page by `tail`. An earlier turn of the same conversation,
    /// whose last page is in this one's text, gives way to it.
    pub(crate) fn ended(&mut self, pages: &[ChainHash], tail: Option<ChainHash>) {
        self.requests += 1;
        let names: HashSet<ChainHash> = pages.iter().copied().collect();
        self.ended.retain(|old| !old.pages.last().is_some_and(|last| names.contains(last)));
        if self.ended.len() == RECENT_ENDS {
            self.ended.pop_front();
        }
        self.ended.push_back(Ended { pages: pages.to_vec(), tail, request: self.requests });
        self.far_newest_at = None;
        self.far_pressed = std::mem::take(&mut self.far_pressed_now);
    }

    /// The pool pages of the conversation whose far K and V rank above the tier of experts
    /// (#246), and which it is. Of the requests that ended last, the one that holds the most
    /// pages of its text in the index for the requests that ended after it (its pages over one
    /// more than those), among those that hold a page `wanted` takes; a tie goes to the newer.
    /// So an agent's short side request does not displace the long conversation it serves
    /// (#332: by the page used last it did), and a conversation the client went on with takes
    /// the rank once it has outlived the older one's age. With no such request (a run that
    /// came back from the drive and has not ended yet), the chain used last as before.
    ///
    /// With its pages stay the partly used ones of its earlier turns that carry a checkpoint. Until
    /// 2026-12-24 only the last turn's did: the checkpoint that turn had resumed from went with its
    /// page, whatever it spared, and the same turn with another last message replayed all of the
    /// text (27 s after 19 922 tokens on Flash-Next).
    fn kept_chain(
        &self,
        wanted: impl Fn(PageId) -> bool,
    ) -> (HashSet<PageId>, Option<KeptConversation>) {
        // The index holds a text from its first page on: it gives pages up from the ends.
        let held = |pages: &[ChainHash]| pages.partition_point(|hash| self.index.holds(*hash));
        let mut scored: Vec<(usize, u64, &Ended)> = self
            .ended
            .iter()
            .map(|ended| (held(&ended.pages), self.requests - ended.request, ended))
            .filter(|(held, ..)| *held > 0)
            .collect();
        // Most pages for their age first: a / (1 + x) against b / (1 + y), in integers.
        scored.sort_by(|(a, x, one), (b, y, other)| {
            let (a, b) = (*a as u128 * u128::from(1 + y), *b as u128 * u128::from(1 + x));
            b.cmp(&a).then(other.request.cmp(&one.request))
        });
        let tails = self.index.cached_tails();
        for (held, after, ended) in &scored {
            let mut pages: HashSet<PageId> = ended.pages[..*held]
                .iter()
                .filter_map(|hash| self.index.page(*hash).map(|(page, ..)| page))
                .collect();
            if *held == ended.pages.len()
                && let Some(page) = ended.tail.and_then(|tail| self.index.tail_page(tail))
            {
                pages.insert(page);
            }
            // Where its turns end inside a page: the tails that carry a checkpoint, no more than
            // there are places.
            let names: HashSet<ChainHash> = ended.pages[..*held].iter().copied().collect();
            let tails = tails.iter().filter(|tail| names.contains(&tail.prior));
            pages.extend(tails.map(|tail| tail.page));
            if pages.iter().any(|page| wanted(*page)) {
                let kept = KeptConversation {
                    request: ended.request,
                    cells: *held as u64 * u64::from(self.cells_per_page),
                    requests_after: *after,
                    among: scored.len(),
                };
                return (pages, Some(kept));
            }
        }
        (self.index.newest_chain(wanted).into_iter().collect(), None)
    }

    /// The checkpoint places of the floor, no more than there are.
    fn floor_places(&self) -> u32 {
        self.floor.min(self.capacity)
    }

    /// Tells the books how much the cache holds on the far side.
    fn tell_far(&self) {
        if let Some(books) = &self.books {
            books.set_context_cached(self.far_held);
            books.set_context_kept(self.far_kept);
        }
    }

    /// Whether the model keeps pool page `page` in host memory.
    fn is_far(&self, page: PageId) -> bool {
        self.far.is_some_and(|far| page.0 >= far.first)
    }

    /// Gives up a far page that only the index holds, from the end of a chain, that is not the
    /// kept conversation's (those rank above the tier of experts and only a running sequence
    /// takes them, [`Cache::give_way`]) and that goes for nothing ([`Cache::far_free`]): one the
    /// drive lacks is written ahead first ([`Cache::write_far_ahead`]) and goes once it is
    /// there, as a page that only RAM holds does (#331: given up unwritten, an older
    /// conversation came back from the drive without its far pages, though the drive had room).
    ///
    /// `free` is [`Cache::far_free`] as the trim began: giving a page up changes no other
    /// page's due state, so the set is made once for every page a trim gives up (review 4: made
    /// for each, a trim that gave up n far pages walked the index n times).
    fn evict_far_unkept(&mut self, pool: &mut PagePool, free: &HashSet<ChainHash>) -> bool {
        let newest = std::mem::take(&mut self.far_newest);
        let went = self
            .evict_far_where(pool, |page, hash| !newest.contains(&page) && free.contains(&hash));
        self.far_newest = newest;
        went
    }

    /// The far pages only the index holds that leave the devices for nothing, by name: every
    /// one without a level on SSD; with one, those the drive has or has been given, those whose
    /// text is not worth writing ([`Cache::text_worth`]), and those whose write failed.
    fn far_free(&self, pool: &PagePool) -> HashSet<ChainHash> {
        let Some(far) = self.far else { return HashSet::new() };
        let only_index = |page: PageId| pool.refcount(page) == 1 && pool.is_cached(page);
        let mut free: HashSet<ChainHash> = self
            .index
            .each_page()
            .filter(|page| page.page.0 >= far.first && only_index(page.page))
            .filter(|page| !self.far_due(page))
            .map(|page| page.hash)
            .collect();
        // Tails go for nothing: the drive keeps a tail with the state at its end only, which
        // goes with it ([`Cache::lost`]).
        free.extend(self.index.each_tail().map(|(hash, _)| hash));
        free
    }

    /// The far page `page`, which only the index holds, is due on the drive before it goes:
    /// there is a level on SSD, the drive lacks it, its text is worth writing, and its write
    /// did not fail.
    fn far_due(&self, page: &CachedPage) -> bool {
        self.ssd
            .as_ref()
            .is_some_and(|ssd| !ssd.over_budget && !ssd.has_or_queued(Kind::Page, page.hash))
            && !self.far_unwritable.contains(&page.hash)
            && !self.in_ram.as_ref().is_some_and(|ram| ram.get(page.hash).is_some())
            && self.text_worth(page.hash, page.parent, page.depth)
    }

    /// The bytes of the far pages not kept above the tier that only the index holds and that
    /// are due on the drive ([`Cache::far_due`]), and of those the writer has and has not
    /// stored yet. Both go once they are written; until then they count as going, as what only
    /// RAM holds does while the writer has it. Only those the far eviction reaches count, in
    /// the order the write-ahead takes them ([`Cache::write_far_ahead`]): a far page behind a
    /// near one (a text whose later pages were near ones that came free) or a kept one is not
    /// written ahead and does not go (review 1 of the ssdwrites lane: counted as going, it was
    /// never written, and the cache stayed busy and above its allowance for good).
    pub(super) fn far_waiting(&self, pool: &PagePool) -> (u64, u64) {
        let Some(far) = self.far else { return (0, 0) };
        let Some(ssd) = self.ssd.as_ref().filter(|_| self.draining.is_none()) else {
            return (0, 0);
        };
        let queued = |page: &CachedPage| ssd.queued.contains(&(Kind::Page, page.hash));
        let order = self.index.eviction_order(
            pool,
            |page, _| page.0 >= far.first && !self.far_newest.contains(&page),
            |page| queued(page) || self.far_due(page),
            usize::MAX,
        );
        let queued = order.iter().filter(|page| queued(page)).count() as u64;
        let due = order.len() as u64 - queued;
        (due * far.page_bytes, queued * far.page_bytes)
    }

    /// Writes ahead the far pages only the index holds that are due on the drive
    /// ([`Cache::far_due`]), in the order the index gives them up (the ends of chains first),
    /// through buffers of RAM that are spare or that its room lets it make: the pages stay where
    /// they are, and the buffers come back when the writer is done. At most half of
    /// [`RESERVE`] pages are with the writer, as reads take at most half the floor; nothing
    /// waits. Between steps, with a level on SSD (#331).
    ///
    /// Late, and only what must go: as many as the trim wants gone and can take only once they
    /// are written (`far_write_want`), the pages of other conversations than the one kept above
    /// the tier. Once a running request had to take room ([`Cache::give_way`]), every due page,
    /// the kept conversation's last, until a whole request ran without taking room: the next
    /// request takes them, and then nothing may wait for the writer. A far page that stays until
    /// the engine ends is written then, if the drive lacks it.
    pub(super) fn write_far_ahead(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) {
        let (Some(far), Some(ssd)) = (self.far, &self.ssd) else { return };
        if self.draining.is_some() || self.giving_way || self.far_held == 0 {
            return;
        }
        let pressed = self.far_pressed || self.far_pressed_now;
        let wanted = match pressed {
            true => usize::MAX,
            false => self.far_write_want.div_ceil(far.page_bytes.max(1)) as usize,
        };
        let room = (RESERVE as usize / 2).saturating_sub(ssd.writing).min(wanted);
        if room == 0 {
            return;
        }
        // The order in which the trim and `give_way` give far pages up: a far page behind a
        // near one or a kept one does not go before it.
        let kept = (!pressed).then_some(&self.far_newest);
        let order = self.index.eviction_order(
            pool,
            |page, _| page.0 >= far.first && !kept.is_some_and(|kept| kept.contains(&page)),
            |page| page.page.0 >= far.first && self.far_due(page),
            room,
        );
        let (mut batch, mut notes) = (Vec::new(), Vec::new());
        for page in order {
            // A page that RAM holds for nothing gives its buffer up for one that would be lost.
            let mut parts = self.ram_buffer_spare();
            if parts.is_none()
                && let Some(hash) = self.in_ram.as_ref().and_then(RamLevel::first_free_page)
            {
                self.ram_give_up(Item::Page, hash);
                parts = self.ram_buffer_spare();
            }
            let Some(parts) = parts else { break };
            self.ssd.as_mut().expect("checked above").queue(Kind::Page, page.hash);
            batch.push(Transfer {
                kind: TransferKind::PageOut,
                object: page.page.0,
                keep_form: false,
                tail: false,
                parts,
                ok: false,
            });
            notes.push(Note::CardsOut { hash: page.hash, parent: page.parent, depth: page.depth });
        }
        self.carry_out(pool, exec, batch, notes);
    }

    /// Gives up a far page that only the index holds and that `which` takes, by its number and
    /// name, from the end of a chain: it leaves the devices as any evicted page does, into RAM
    /// when the allowance has room, and otherwise nowhere: it never waits for the drive
    /// ([`Cache::push_leaving`]). Whether one went.
    fn evict_far_where(
        &mut self,
        pool: &mut PagePool,
        which: impl Fn(PageId, ChainHash) -> bool,
    ) -> bool {
        let Some(far) = self.far else { return false };
        let left_behind = self.left_behind();
        let Some(evicted) =
            self.index.evict_where(pool, |page, hash| page.0 >= far.first && which(page, hash))
        else {
            return false;
        };
        let page = evicted.page;
        self.leave_cards(evicted, &left_behind);
        self.evictions += 1;
        self.far_held = self.far_held.saturating_sub(far.page_bytes);
        if self.far_newest.remove(&page) {
            self.far_kept = self.far_kept.saturating_sub(far.page_bytes);
        }
        self.tell_far();
        true
    }

    /// The far pages only the index holds from which no start can resume, for a model with
    /// recurrent state and no level on SSD: no checkpoint lies at such a page or deeper on its
    /// chain, in the index or in RAM, so a prompt that finds them replays every one of them
    /// (#198: after a trim cut the end of a 121k history with its checkpoint, the prompt cache
    /// of the 35B at `--ram 15G` kept 380 such pages, 505 MiB, and every follow-up found 42k
    /// tokens and replayed all of them). Empty while a checkpoint is on its way to a place
    /// (a save or a restore the next record carries), and for a model without recurrent state,
    /// whose pages are found without a checkpoint, and with a level on SSD, which may hold
    /// the state of any of them.
    fn dead_far(&self, pool: &PagePool) -> HashSet<PageId> {
        let Some(far) = self.far else { return HashSet::new() };
        if !self.recurrent
            || self.ssd.is_some()
            || !self.saves.is_empty()
            || !self.restores.is_empty()
        {
            return HashSet::new();
        }
        let pages = self.index.cached_pages();
        // What each page and each page in RAM goes on from.
        let mut parent: HashMap<ChainHash, ChainHash> =
            pages.iter().map(|page| (page.hash, page.parent)).collect();
        // Where a start can resume: a checkpoint of the index, of a tail (at the page it hangs
        // under), or in RAM.
        let mut ends: Vec<ChainHash> =
            pages.iter().filter(|page| page.checkpoint.is_some()).map(|page| page.hash).collect();
        ends.extend(self.index.cached_tails().iter().map(|tail| tail.prior));
        if let Some(ram) = &self.in_ram {
            for hash in ram.in_order() {
                let Some(entry) = ram.get(hash) else { continue };
                match &entry.tail {
                    None => {
                        parent.entry(hash).or_insert(entry.parent);
                        if entry.checkpoint.is_some() {
                            ends.push(hash);
                        }
                    }
                    Some(_) if entry.checkpoint.is_some() => ends.push(entry.parent),
                    Some(_) => {}
                }
            }
        }
        // Every page a start can resume beyond: the ends and what they go on from.
        let mut live = HashSet::new();
        for end in ends {
            let mut at = end;
            while live.insert(at) {
                match parent.get(&at) {
                    Some(up) => at = *up,
                    None => break,
                }
            }
        }
        pages
            .iter()
            .filter(|page| {
                page.page.0 >= far.first
                    && pool.refcount(page.page) == 1
                    && !live.contains(&page.hash)
            })
            .map(|page| page.page)
            .collect()
    }

    /// Gives up the far pages no start can resume from ([`Cache::dead_far`]), whatever the
    /// allowance: they hold RAM that the tier of experts and the checkpoints can use, for
    /// nothing. They find no buffer in RAM. Whether one went.
    fn evict_dead_far(&mut self, pool: &mut PagePool, exec: &mut dyn Executor) -> bool {
        let dead = self.dead_far(pool);
        if dead.is_empty() {
            return false;
        }
        self.giving_way = true;
        let mut gone = false;
        // A dead page has only dead pages below it: they go from the chain's end.
        while self.evict_far_where(pool, |page, _| dead.contains(&page)) {
            gone = true;
        }
        self.settle_leaving(pool, exec);
        self.giving_way = false;
        gone
    }

    /// The policy with the budget the checkpoints have now: what the books
    /// allow but the floor of pages, and never more than the budget the places
    /// were counted for. Pages in RAM above their floor make room for
    /// checkpoints, not the other way round, and so do the far pages only the
    /// index holds: the allowance does not count them, and until 2026-11-28
    /// they took the place of the floor while the cache held less than its
    /// allowance, so that nothing made them go (#98).
    fn policy_now(&self) -> CheckpointPolicy {
        let allowed = self.allowance().saturating_sub(self.page_floor);
        // The floor's places are there whatever the budget: one chunk may hold more of them.
        let budget = self.policy.budget_bytes.max(self.place_floor).min(allowed);
        // As many places as the budget holds as the books count them: the
        // floor's two in a chunk of their own, then whole chunks where places
        // share one (#78).
        let budget = match self.books.as_ref() {
            Some(_) if self.bytes > 0 => {
                let most = (budget / self.bytes).min(u64::from(self.capacity)) as u32;
                // What places 0..fit hold grows with fit. Mostly all of them
                // fit; else the first that does not ends it.
                let books = self.books.as_ref();
                let all = books.and_then(|books| books.chunk_use(0..most));
                let mut fit = most;
                if self.held_by(all.as_ref(), u64::from(most)) > budget {
                    let mut chunks = books.and_then(|books| books.chunk_use([]));
                    fit = 0;
                    while fit < most
                        && self.adds(chunks.as_ref(), u64::from(fit), fit)
                            + self.held_by(chunks.as_ref(), u64::from(fit))
                            <= budget
                    {
                        if let Some(chunks) = &mut chunks {
                            chunks.add(fit);
                        }
                        fit += 1;
                    }
                }
                // At the floor the cache keeps its places and no more: the rest of it is
                // for the pages that leave the devices.
                if allowed <= self.place_floor {
                    fit = fit.min(self.floor);
                }
                u64::from(fit) * self.bytes
            }
            _ => budget,
        };
        CheckpointPolicy { budget_bytes: budget, ..self.policy }
    }

    fn mark(&self, place: u32, live: bool) {
        if let Some(books) = &self.books {
            books.place_live(place, live);
        }
    }

    /// The record that was written last has run: the places that were freed
    /// before it are unused. Call it between steps only.
    fn settle(&mut self) {
        for place in std::mem::take(&mut self.ran) {
            if self.free_places.contains(place) {
                self.mark(place, false);
            }
        }
    }

    /// The names of the full pages of `tokens`.
    /// Whether the model has recurrent state, which a start restores.
    pub(crate) fn recurrent(&self) -> bool {
        self.recurrent
    }

    #[cfg(test)]
    pub(crate) fn restore_count(&self) -> usize {
        self.restores.len()
    }

    #[cfg(test)]
    pub(crate) fn reserved_count(&self) -> usize {
        self.reserved.len()
    }

    /// The root a LoRA configuration's chain starts from: the model's root, extended by the
    /// configuration's words (`lora_key`), so two configurations never share state.
    fn chain_root(&self, lora_key: &[u64]) -> ChainHash {
        if lora_key.is_empty() { self.root } else { self.root.extend(lora_key) }
    }

    #[cfg(test)]
    pub(crate) fn chain(&self, tokens: &[u64]) -> Chain {
        self.chain_for(tokens, &[])
    }

    /// [`Cache::chain`] for a LoRA configuration named by `lora_key`.
    pub(crate) fn chain_for(&self, tokens: &[u64], lora_key: &[u64]) -> Chain {
        let mut chain = Chain::new(self.chain_root(lora_key), self.cells_per_page);
        chain.name(tokens);
        chain
    }

    /// The chain of a sequence that starts from `found`, for a LoRA configuration named by
    /// `lora_key`, with the full pages of `tokens` named.
    pub(crate) fn chain_after_for(
        &self,
        found: &PrefixMatch,
        tokens: &[u64],
        lora_key: &[u64],
    ) -> Chain {
        let mut chain = Chain::resumed(self.chain_root(lora_key), self.cells_per_page, found);
        chain.name(tokens);
        chain
    }

    /// What the cache has for a prompt of `tokens` (named in `chain`), whose
    /// last token is always computed. The matched pages count as used.
    ///
    /// With `exec`, what RAM holds of the prompt after the pages the index
    /// has is copied to the devices first and enters the index. Only while
    /// no step is planned: the copies take pages of the pool, which the
    /// accounting of the step has to see.
    pub(crate) fn probe(
        &mut self,
        pool: &mut PagePool,
        exec: Option<&mut dyn Executor>,
        chain: &Chain,
        tokens: &[u64],
    ) -> Probe {
        self.look(pool, exec, chain, tokens, true)
    }

    /// [`Cache::probe`] for a request that waits, which has asked the drive `asks` times so far.
    /// After [`ASKS`] times it goes on with what the devices have. What came back can go again
    /// before the request starts: what comes for several at once can be more than the cache holds,
    /// and a place may lie in a chunk that the allowance has no room for. Without a bound each
    /// look asked the drive again then, for ever (#491, found by `tests/cache/histories.rs`).
    pub(crate) fn probe_for(
        &mut self,
        pool: &mut PagePool,
        exec: Option<&mut dyn Executor>,
        chain: &Chain,
        tokens: &[u64],
        asks: &mut u32,
    ) -> Probe {
        let imports = |cache: &Self| cache.ssd.as_ref().map_or(0, |ssd| ssd.imports());
        let before = imports(self);
        let probe = self.look(pool, exec, chain, tokens, *asks < ASKS);
        *asks += u32::from(imports(self) != before);
        probe
    }

    fn look(
        &mut self,
        pool: &mut PagePool,
        exec: Option<&mut dyn Executor>,
        chain: &Chain,
        tokens: &[u64],
        ask: bool,
    ) -> Probe {
        let mut exec = exec;
        let looked = &tokens[..tokens.len() - 1];
        let mut found = self.index.lookup_chain(chain, looked);
        let mut brought = 0;
        // A prompt long enough for the drive makes the pages it shares worth
        // writing, as its sequence would once it holds that many cells
        // ([`Cache::note`]): a checkpoint of them that the index gives up
        // while it is computed goes to the drive ([`Cache::index_state_out`]).
        if exec.is_some()
            && self.ssd.as_ref().is_some_and(|ssd| tokens.len() as u64 >= ssd.min_cells())
        {
            self.worth.extend(found.hashes.iter().copied());
        }
        // A checkpoint that left its place for the drive goes to the writer
        // now, where the look below waits for it ([`Cache::want_state`]);
        // the pages that leave the devices go at the next pump, as before.
        if let Some(exec) = exec.as_deref_mut()
            && self.ssd.is_some()
            && !self.states_out.is_empty()
        {
            let mut pages = std::mem::take(&mut self.leaving);
            self.settle_leaving(pool, exec);
            pages.append(&mut self.leaving);
            self.leaving = pages;
        }
        if exec.is_some() && found.computing.is_none() && self.ssd.is_some() {
            // Pages of the prompt on their way from RAM to the drive come back
            // to RAM first, so that the run below finds them.
            let total = (looked.len() / self.cells_per_page as usize).min(chain.hashes().len());
            let have = found.pages.len().min(total);
            self.await_transit(&chain.hashes()[have..total]);
            // And the tail that goes on where those end.
            let tails = self.tails_in_ram(chain, looked, have, total);
            self.await_transit(&tails);
        }
        if let (Some(exec), None) = (exec, found.computing) {
            brought = self.import_from_ram(pool, exec, chain, tokens, &found);
            if brought > 0 {
                found = self.index.lookup_chain(chain, looked);
            }
        }
        // What the index does not have may be on SSD: a run of pages that is
        // brought back holds the prompt as a page that is being computed does.
        if ask && self.ssd.is_some() && found.computing.is_none() {
            let total = looked.len() / self.cells_per_page as usize;
            let owner = self.import_owner();
            // Where the cache can resume already: what comes back must lie deeper.
            let beyond = match self.recurrent {
                true => {
                    let resume = self.policy.resume(&found, tokens.len() as u64);
                    if resume.restore.is_some() { resume.replay.start } else { 0 }
                }
                false => found.cells(self.cells_per_page),
            };
            let (cells, have) = (u64::from(self.cells_per_page), found.pages.len());
            let ssd = self.ssd.as_mut().expect("checked above");
            found.computing =
                ssd.want(&mut self.index, chain, looked, cells, have, total, beyond, owner);
        }
        // A checkpoint the index lost on a page it holds may be on the drive.
        if ask && self.recurrent && self.ssd.is_some() && found.computing.is_none() {
            found.computing = self.want_state(&found, tokens.len() as u64);
        }
        let cached = found.cells(self.cells_per_page).min(tokens.len() as u64);
        let resume = if self.recurrent {
            self.policy.resume(&found, tokens.len() as u64)
        } else {
            Resume {
                cached_cells: cached,
                restore: None,
                replay: 0..0,
                compute: cached..tokens.len() as u64,
            }
        };
        let idle_full =
            found.pages.iter().copied().filter(|page| pool.refcount(*page) == 1).count() as u32;
        let idle_tail = found.tail.is_some_and(|tail| pool.refcount(tail.page) == 1);
        let restored = resume.restore.and_then(|id| self.placed.get(&(id.0 as u32)).copied());
        let wants = found.computing.map(|(hash, _)| hash).or(restored);
        Probe { found, resume, idle_full, idle_tail, brought, wants }
    }

    /// The first position in `(from, to]` at which a checkpoint is due for a
    /// sequence of a prompt of `prompt_len` cells, whose parts end at
    /// `boundaries` and whose last checkpoint is at `last`, or `None`.
    pub(crate) fn capture(
        &self,
        prompt_len: u32,
        boundaries: &[Boundary],
        last: u64,
        from: u64,
        to: u64,
    ) -> Option<u64> {
        self.policy.next_capture(u64::from(prompt_len), boundaries, last, from, to)
    }

    /// Whether a checkpoint at `at` lies at a root of the prompt whose parts
    /// end at `boundaries`.
    pub(crate) fn at_root(&self, boundaries: &[Boundary], at: u64) -> bool {
        self.policy.at_root(boundaries, at)
    }

    /// The pages and checkpoints in RAM that hang on the index's pages and
    /// tails: for the counters.
    pub(crate) fn ram_counters(&self) -> RamCounters {
        self.in_ram.as_ref().map_or_else(RamCounters::default, RamLevel::snapshot)
    }

    /// The transfers of the levels below the devices, counted once.
    pub(crate) fn transfer_counters(&self) -> TransferCounters {
        self.transfers
    }

    /// Whether saves wait for the next record and a level on SSD would write
    /// what they save as the engine ends ([`Cache::drain`]). Without a level
    /// on SSD the places go with the engine, and a save is worth nothing then.
    pub(crate) fn has_saves_for_the_drive(&self) -> bool {
        self.ssd.is_some() && !self.saves.is_empty()
    }

    /// Writes the copies for this record and starts the next ones afresh.
    /// What is leaving must have left before ([`Cache::settle_leaving`]).
    /// `checks` says which sequences the record's step checks: the saves it carries for them,
    /// and the ones earlier records carried that no check has passed yet, are given up if
    /// the step finds a sequence wrong ([`Cache::forget_slot`]).
    pub(crate) fn write_copies(
        &mut self,
        writer: &mut RecordWriter<'_>,
        checks: Checks<'_>,
    ) -> Result<(), RecordFull> {
        debug_assert!(self.leaving.is_empty() && self.states_out.is_empty());
        // The record before this one has run.
        self.settle();
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.saves);
        self.scratch.extend_from_slice(&self.restores);
        writer.copies(&self.scratch, &self.page_copies)?;
        // The step before ended without a fault of the saves it checked (or `forget_slot`
        // took them), and a place given up since names something else by now.
        let (resumed, placed) = (matches!(checks, Checks::Resumed), &self.placed);
        self.written.retain(|w| (resumed || !w.checked) && placed.get(&w.place) == Some(&w.hash));
        for copy in &self.saves {
            if let (Some(owner), Some(hash)) =
                (self.save_owners.get(&copy.place), self.placed.get(&copy.place))
            {
                self.written.push(Written {
                    slot: copy.slot,
                    place: copy.place,
                    owner: *owner,
                    hash: *hash,
                    checked: false,
                });
            }
        }
        if let Checks::Step(has_rows_of) = checks {
            for w in &mut self.written {
                w.checked |= has_rows_of(w.slot);
            }
        }
        self.save_owners.clear();
        self.saves.clear();
        self.restores.clear();
        self.page_copies.clear();
        // What was freed while this record was planned, and the places whose
        // restores run with it, are unused once it has run.
        self.ran = std::mem::take(&mut self.settling);
        self.ran.extend(&self.deferred);
        self.free_places.extend(self.deferred.drain(..));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
