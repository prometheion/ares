//! The engine's page-locked host memory, kept in one set of books.
//!
//! The engine has one limit of host RAM (see "Host memory" in
//! `docs/dev/architecture/host-memory.md`), and the users of that memory make room for each
//! other by rank. Page-locked memory is what the devices copy to and from
//! without a bounce buffer, so it is where state that lives in RAM has to be;
//! today there are four users:
//!
//! - the step record and the read-back buffers, which the executor needs to
//!   run at all (required), and whatever else a model's parts must have
//!   ([`crate::Model::pinned_ram`]);
//! - the tier of experts in host memory (elastic, the highest rank: it is
//!   what keeps a mixture-of-experts model from reading its experts from
//!   disk, and it gives way to nothing but what is required). It is locked in
//!   pieces ([`PinnedRam::expert_pieces`]), as many as its allowance holds;
//! - the K/V of the context beyond VRAM (required: a running sequence cannot
//!   do without its cells), in a range of address space per device part that
//!   is locked and mapped for the device in pieces as its pages come into use
//!   ([`PinnedRam::context_region`]). It takes its memory from the elastic
//!   users as it grows and gives it back as its pages are freed;
//! - the prompt cache in RAM (elastic, the lowest rank: a cache gives way to
//!   whatever needs the memory): the checkpoints of recurrent state, which a
//!   device part locks in chunks when a place is first used, so the memory
//!   the cache holds is the memory it has used and not the whole budget
//!   ([`PlaceChunks`]), and the pages that left the devices, a buffer per
//!   device share of a page ([`PinnedRam::cache_buffer`]). A cache keeps a few
//!   places (for a model with recurrent state) whatever the machine has, and
//!   with a level on SSD a few pages as well: state passes through them on
//!   its way to the drive and back. That is the cache's floor
//!   ([`PinnedRam::want_cache`]), and neither the tier of experts nor the
//!   machine is given it.
//!
//! # The limit and the allowances
//!
//! The limit is the most the engine may ever lock: a booking beyond it is
//! refused, and the refusal says who holds what. Below it the elastic users
//! keep to an **allowance**, which says how much each may hold now. The rank
//! decides it: the required users take what they need, the tier of experts
//! may hold all the limit leaves but the prompt cache's floor, and the prompt
//! cache what the tier does not want, at least its floor. An engine that
//! follows the machine ([`PinnedRam::following`]) is also held to what the
//! [`Machine`] lets each have, look by look, from the memory the machine
//! really has (the machine shares it out by the same rank, the tiers of all
//! engines first); the tier and the prompt cache then give memory back to the
//! system when their allowance falls and take it again when it rises (the
//! tier through the hook of [`PinnedRam::on_experts`], the prompt cache
//! through [`PinnedRam::on_cache`] and [`PinnedRam::sweep_checkpoints`]).
//! With a fixed limit ([`PinnedRam::new`]) nothing else bounds them.
//!
//! # What the devices reach
//!
//! On Vulkan the memory the devices reach has a limit of its own, the cap of their host heap
//! ([`PinnedRam::cap_visible`], #568). Everything here is booked under both, and the tier of
//! experts alone may go beyond the cap: what does not fit there takes ordinary memory, which
//! counts against the limit and not against the cap. The allowance of the prompt cache is what the cap leaves, as
//! if the tier had no ordinary memory; the tier's is what the limit leaves, with a part of it
//! that may be the devices' ([`PinnedRam::experts_visible_most`]).
//!
//! The books are shared by the executor and the device threads, so they sit
//! behind a lock; a booking is recorded in the same call that grants it, and
//! a chunk gives its bytes back when it is dropped.

mod cgroup;
mod machine;
mod ordinary;

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use ares_core::units::Bytes;
use ares_cuda::DevicePtr;
use ares_gpu::{HostDevice, HostLock, HostPinned};
use ares_store::Aligned;

pub(crate) use machine::{Follow, share};
pub use machine::{Look, Machine, Meminfo, MemorySource, Rule, Verdict};
use ordinary::Ordinary;
pub use ordinary::unlocked_bytes;

use crate::error::RuntimeError;
use crate::expert_store::{Claim, Locked, Locker, Place, PoolSeat, StoreError, Worth, worth_past};
use crate::model::ModelError;

/// The conversations in the prompt cache that rank above the tier of experts, as the cache weighed
/// them (`cache/weigh.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kept {
    /// How many there are, and the cells of their texts.
    pub conversations: u32,
    pub cells: u64,
    /// Bytes of K and V beyond VRAM that only the prompt cache holds.
    pub far: u64,
    /// Bytes of checkpoints and pages in RAM above the prompt cache's floor.
    pub own: u64,
    /// The bytes of the tier whose slots spare more than the last of them.
    pub before: u64,
}

/// What the tier of experts in RAM spares, for the weighing of the prompt cache against it: told
/// by the tier as its steps measure it ([`PinnedRam::set_experts_worth`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertsWorth {
    /// What a byte of its slots spares a step, in seconds, the most worth first: the picks of the
    /// expert the slot holds times a read from the drive.
    pub slots: Worth,
    /// Seconds a byte takes from the drive. A prompt read in wide steps picks nearly every
    /// expert, so each byte that is not in RAM costs it this much a step.
    pub drive: f64,
}

/// Who holds the engine's page-locked memory, by rank: what the executor
/// cannot run without and the K/V of running sequences beyond VRAM first,
/// then the tier of experts (a step that misses an expert waits for the
/// drive, which is the one thing that makes such a model slow), then the
/// prompt cache (a prompt that finds less of itself there computes more rows,
/// and nothing else suffers).
struct Books {
    /// The most the engine may lock: `limit_asked`, or less under the cap of the engines that
    /// share a limit ([`Machine::set_cap`]).
    limit: u64,
    limit_asked: u64,
    /// The most of it that may be memory the devices reach ([`PinnedRam::cap_visible`]): all of it
    /// without such a cap (`u64::MAX`).
    visible: u64,
    /// The step record and the read-back buffers.
    required: u64,
    /// The K/V of the context beyond VRAM, and what it will hold once the
    /// pieces of the step that begins are locked: the elastic users make room
    /// for that much before the pieces are booked. Of it, `context_cached`
    /// are pages that only the prompt cache holds: they rank as prompt cache
    /// (the owner's rule of 2026-11-22), so they count in the prompt cache's
    /// share and not against the tier of experts.
    context: u64,
    context_target: u64,
    context_cached: u64,
    /// `context_cached` at the machine's last look: what came since was the running sequences'
    /// until then, and nobody has to give anything for it ([`Books::cache_allow`]).
    cached_seen: u64,
    /// The conversations that spare more than the experts they displace ([`PinnedRam::set_kept`]):
    /// what they hold is the prompt cache's, and comes before the slots that spare less.
    kept: Kept,
    /// The prompt cache in RAM: checkpoints of recurrent state and pages.
    cache: u64,
    /// The bytes of `cache` that are pages; the rest are checkpoints.
    pages: u64,
    /// The tier of experts, and the bytes of it in ordinary memory, which no device reaches.
    experts: u64,
    ordinary: u64,
    /// The most the tier of experts can use, and the part of it the tier
    /// never gives up (its staging slots; the slots it holds when it finds
    /// nothing more to give are `experts_stuck`).
    experts_want: u64,
    experts_floor: u64,
    /// What the tier's slots spare, `None` before it has measured it.
    experts_worth: Option<ExpertsWorth>,
    /// What the tier held when it last found nothing more to give (its slots
    /// busy, or at their fewest): its floor until it gives or takes a piece
    /// again, which forgets it. 0: none.
    experts_stuck: u64,
    /// The most the prompt cache can use: the conductor's budget. And the
    /// part of it the cache keeps whatever the machine has: a few checkpoint
    /// places for a model with recurrent state ([`crate::floor_places`]), and
    /// a few pages when its level on SSD moves state through RAM.
    cache_want: u64,
    place_floor: u64,
    pages_floor: u64,
    /// What the machine lets the tier and the prompt cache hold above their
    /// floors; no bound with a fixed limit.
    experts_allow: u64,
    cache_allow: u64,
    /// A release that is being timed: when the machine asked for it, and
    /// what the elastic users hold once it is done.
    asked: Option<(std::time::Duration, u64)>,
}

/// A user of the books.
#[derive(Clone, Copy, Debug)]
enum User {
    Required,
    Context,
    Cache,
    Experts,
    /// The tier of experts, in ordinary memory.
    Ordinary,
}

impl Books {
    fn used(&self) -> u64 {
        self.required + self.context + self.cache + self.experts
    }

    fn held(&mut self, user: User) -> &mut u64 {
        match user {
            User::Required => &mut self.required,
            User::Context => &mut self.context,
            User::Cache => &mut self.cache,
            User::Experts | User::Ordinary => &mut self.experts,
        }
    }

    /// What is held of the memory the devices reach.
    fn used_visible(&self) -> u64 {
        self.used() - self.ordinary
    }

    /// Books `bytes` for `user` when the limit has room for them, and the memory the devices
    /// reach where it is that, or says how many bytes it lacks.
    fn grow(&mut self, user: User, bytes: u64) -> Result<(), u64> {
        let ordinary = matches!(user, User::Ordinary);
        let mut missing = self.used().saturating_add(bytes).saturating_sub(self.limit);
        if !ordinary {
            let visible = self.used_visible().saturating_add(bytes);
            missing = missing.max(visible.saturating_sub(self.visible));
        }
        if missing > 0 {
            return Err(missing);
        }
        *self.held(user) += bytes;
        if ordinary {
            self.ordinary += bytes;
        }
        Ok(())
    }

    /// `user` gave `bytes` back.
    fn shrink(&mut self, user: User, bytes: u64) {
        let held = self.held(user);
        *held = held.saturating_sub(bytes);
        if matches!(user, User::Ordinary) {
            self.ordinary = self.ordinary.saturating_sub(bytes);
        }
    }

    /// Why `bytes` more for `what` do not fit: who holds the limit.
    fn refusal(&self, bytes: u64, what: &str) -> String {
        let short = self.used().saturating_add(bytes) > self.limit;
        let limit = match short || self.visible >= self.limit {
            true => format!("the RAM limit of {}", Bytes(self.limit)),
            false => format!(
                "the {} of RAM the devices can reach (the cap of their host heap)",
                Bytes(self.visible)
            ),
        };
        format!("{limit} has no room for {} more of {what}: {}", Bytes(bytes), self.holders())
    }

    /// Who holds the limit.
    fn holders(&self) -> String {
        let ordinary = match self.ordinary {
            0 => String::new(),
            bytes => format!(", {} of it in ordinary RAM the devices do not reach", Bytes(bytes)),
        };
        format!(
            "the buffers the engine needs to run (the step record, the read-back, the model's own) \
             hold {}, the K/V beyond VRAM {} (of which the prompt \
             cache's {}, and of that the conversations kept above the tier {}), the tier of experts {} (it \
             cannot give up {}{ordinary}), the prompt cache {}",
            Bytes(self.required),
            Bytes(self.context),
            Bytes(self.context_cached),
            Bytes(self.kept_far()),
            Bytes(self.experts),
            Bytes(self.experts_floor()),
            Bytes(self.cache),
        )
    }

    /// What `limit` leaves for the elastic users: the K/V of running
    /// sequences beyond VRAM is not theirs; that of pages only the prompt
    /// cache holds is the prompt cache's.
    fn room_in(&self, limit: u64) -> u64 {
        let context = self.context.max(self.context_target);
        let running = context.saturating_sub(self.context_cached);
        limit.saturating_sub(self.required + running)
    }

    /// What the elastic users may hold of the memory the devices reach.
    fn elastic_room(&self) -> u64 {
        self.room_in(self.limit.min(self.visible))
    }

    /// What the prompt cache holds: its own bookings and the K/V beyond
    /// VRAM of the pages only it holds.
    fn cache_usage(&self) -> u64 {
        self.cache + self.context_cached
    }

    /// What the tier of experts cannot give up now: the part it cannot work
    /// without, or what it held when it last found nothing more to give.
    fn experts_floor(&self) -> u64 {
        self.experts_floor.max(self.experts_stuck)
    }

    /// The part of it that lies in memory the devices reach.
    fn experts_floor_visible(&self) -> u64 {
        // The part it cannot work without is its staging, which is never ordinary memory.
        self.experts_floor.max(self.experts_stuck.saturating_sub(self.ordinary))
    }

    /// The prompt cache's floor, never more than it can use: its checkpoint
    /// places and the pages its level on SSD moves state through. The tier of
    /// experts does not take it; the K and V of running sequences beyond VRAM
    /// do. The far K and V that only the prompt cache holds are no part of it:
    /// they rank below the tier of experts, as all of the prompt cache does (the
    /// owner's order, #200; from 2026-11-25 to 2026-12-06 the floor kept one
    /// request's of them from the tier, with every page but page 0 in RAM a
    /// whole conversation's, up to 10.4 GiB of the 35B at its own context).
    fn cache_floor(&self) -> u64 {
        (self.place_floor + self.pages_floor).min(self.cache_want)
    }

    /// The bytes of the tier that come before the conversations kept above the rest of it: the
    /// slots that spare more than they do, and what it cannot give up.
    fn experts_before(&self) -> u64 {
        self.kept.before.min(self.experts_want).max(self.experts_floor_visible())
    }

    /// The K and V beyond VRAM of the conversations kept above the tier.
    fn kept_far(&self) -> u64 {
        self.kept.far.min(self.context_cached)
    }

    /// What the conversations kept above the tier hold above the prompt cache's floor, as far as
    /// the limit has room beside the slots that spare more.
    fn cache_kept(&self) -> u64 {
        let before = self.experts_before() + self.cache_floor();
        let kept = self.kept_far() + self.kept.own;
        kept.min(self.elastic_room().saturating_sub(before))
    }

    /// What the machine lets the prompt cache hold above its floor: its share of the last look, and
    /// what sequences left since to the conversations kept above the tier.
    fn cache_allow(&self) -> u64 {
        self.cache_allow.saturating_add(self.kept_grew())
    }

    /// Of what came since the last look, no more than the conversations kept above the tier hold:
    /// the rest is on its way out.
    fn kept_grew(&self) -> u64 {
        self.cached_grew().min(self.kept_far())
    }

    /// The K and V that sequences left to the prompt cache since the machine's last look.
    fn cached_grew(&self) -> u64 {
        self.context_cached.saturating_sub(self.cached_seen)
    }

    /// What the tier of experts and the prompt cache may hold now, by rank:
    /// the tier all the room the limit leaves the two but the prompt cache's
    /// floor and the conversations kept above the tier, the prompt cache what
    /// the tier does not want (or holds), at least its floor; each no more than
    /// the machine lets it hold above its floor.
    fn allowances(&self) -> (u64, u64) {
        let cache_floor = self.cache_floor();
        let room = self.elastic_room().saturating_sub(cache_floor);
        let most = self.experts_visible_most();
        let whole = self.room_in(self.limit).saturating_sub(cache_floor + self.cache_kept());
        let experts = self.experts_floor().saturating_add(self.experts_allow).min(whole);
        let tier = self.experts_want.min(most).max(self.experts - self.ordinary);
        (experts, cache_floor + self.cache_allow().min(room.saturating_sub(tier)))
    }

    /// What the tier of experts may hold of the memory the devices reach: all of it but the
    /// prompt cache's floor and the conversations kept above the tier.
    fn experts_visible_most(&self) -> u64 {
        self.elastic_room().saturating_sub(self.cache_floor() + self.cache_kept())
    }

    /// What the tier of experts and the prompt cache can use above their
    /// floors within the room the limit leaves them, by the same rank, and what of
    /// each comes first: what the machine shares out.
    fn wants(&self) -> (Want, Want) {
        let cache_floor = self.cache_floor();
        let room = self.elastic_room().saturating_sub(self.experts_floor_visible() + cache_floor);
        let whole = self.room_in(self.limit).saturating_sub(self.experts_floor() + cache_floor);
        let kept = self.cache_kept();
        let use_most = self.experts_want.saturating_sub(self.experts_floor());
        let experts = use_most.min(whole.saturating_sub(kept));
        let can = self.cache_want.saturating_sub(cache_floor);
        let cache = can.max(kept).min(room - use_most.min(room - kept));
        // Without a conversation above the tier all of it comes first.
        let before = match kept {
            0 => experts,
            _ => self.experts_before().saturating_sub(self.experts_floor()).min(experts),
        };
        (Want { most: experts, first: before }, Want { most: cache, first: kept.min(cache) })
    }
}

/// What an elastic user can use above its floor, and the part of it that is served before the
/// other user's rest ([`machine`]): of the tier of experts the slots that spare more than the
/// conversations kept above it, of the prompt cache those conversations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Want {
    pub most: u64,
    pub first: u64,
}

/// What the tier of experts is called with: the books and its allowance.
type ExpertsHook = Arc<dyn Fn(&PinnedRam, u64) + Send + Sync>;
/// What wakes the prompt cache to give memory back.
type CacheHook = Arc<dyn Fn(&PinnedRam) + Send + Sync>;

#[derive(Default)]
struct Hooks {
    experts: Option<ExpertsHook>,
    cache: Option<CacheHook>,
}

/// What an engine's elastic users hold and can use, for the machine.
pub(crate) struct Wants {
    /// Everything the engine has booked.
    pub locked: u64,
    /// The K and V that only the prompt cache holds, and what of it came since the last look to
    /// the conversations kept above the tier.
    pub cached: u64,
    pub kept_grew: u64,
    /// The tier of experts, above its floor.
    pub experts_held: u64,
    pub experts_want: Want,
    /// The prompt cache, above its floor.
    pub cache_held: u64,
    pub cache_want: Want,
    /// The model's seat in the pool of expert tiers, and its claim on the machine's memory
    /// there (`expert_store/pool.rs`): its hot set in RAM above the tier's floor, and its heat.
    pub seat: Option<Arc<PoolSeat>>,
    pub claim: Claim,
    /// The engine shares the machine's cap ([`Machine::set_cap`]).
    pub shares: bool,
}

pub(crate) struct Shared {
    books: Mutex<Books>,
    machine: Option<Arc<Machine>>,
    hooks: Mutex<Hooks>,
    /// The checkpoint places the conductor has in use.
    live: Mutex<Vec<bool>>,
    /// The places of every device part, and how many of the first ones are the prompt cache's
    /// floor ([`PinnedRam::keep_places`]).
    chunks: Mutex<Vec<Weak<PlaceChunks>>>,
    floor_places: AtomicU32,
    /// The devices that the pages of the prompt cache are locked for, one
    /// per device part; none for an executor without devices, whose pages
    /// are ordinary memory, booked all the same.
    devices: Mutex<Vec<HostDevice>>,
    /// The tier of experts' seat in the pool of the process's expert tiers.
    seat: Mutex<Option<Arc<PoolSeat>>>,
    /// The engine shares the cap of [`Machine::set_cap`] with the others that share it.
    shares: AtomicBool,
    /// The engine has gone, and the books last as long as what its late writer holds.
    retired: AtomicBool,
}

impl Shared {
    fn books(&self) -> MutexGuard<'_, Books> {
        self.books.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The limit and who holds it now, for a message ([`PinnedRam::who_holds`]).
    fn who_holds(&self) -> String {
        let books = self.books();
        if books.visible < books.limit {
            format!(
                "the limit is {}, of which the devices reach {}; {}",
                Bytes(books.limit),
                Bytes(books.visible),
                books.holders()
            )
        } else {
            format!("the limit is {}; {}", Bytes(books.limit), books.holders())
        }
    }

    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }

    /// The part of the limit that the engine had of its own, and has given back, is the cap's.
    pub(crate) fn joins_the_cap(&self) {
        self.shares.store(true, Ordering::Release);
    }

    pub(crate) fn shares(&self) -> bool {
        self.shares.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The engine may lock at most `cap` (`None`: what it asked for), when it shares the cap.
    pub(crate) fn cap_limit(&self, cap: Option<u64>) {
        let mut books = self.books();
        books.limit = cap.map_or(books.limit_asked, |cap| cap.min(books.limit_asked));
    }

    pub(crate) fn wants(&self) -> Wants {
        let seat = self.seat.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let books = self.books();
        let (experts_want, cache_want) = books.wants();
        let claim = Claim {
            want: experts_want.most,
            floor: seat.as_ref().map_or(0, |seat| {
                seat.floor(Place::Ram).saturating_sub(books.experts_floor()).min(experts_want.most)
            }),
            heat: seat.as_ref().map_or(0.0, |seat| seat.heat()),
            // The worth counts from the first RAM slot past VRAM, the claim above the books'
            // floor: where the tier found nothing more to give, that floor holds slots beside
            // the staging, and the worth goes past them (review of #211).
            worth: seat.as_ref().and_then(|seat| seat.worth(Place::Ram)).map(|worth| {
                worth_past(&worth, books.experts_floor().saturating_sub(books.experts_floor))
            }),
        };
        Wants {
            shares: self.shares(),
            locked: books.used(),
            cached: books.context_cached,
            kept_grew: books.kept_grew(),
            experts_held: books.experts.saturating_sub(books.experts_floor()),
            experts_want,
            cache_held: books.cache_usage().saturating_sub(books.cache_floor()),
            cache_want,
            seat,
            claim,
        }
    }

    /// Sets what the tier of experts and the prompt cache may hold above
    /// their floors. `holds` is what the two hold at `now` and
    /// `over` how much of it is more than they may together: when a release that was
    /// asked for at an earlier look is done, the time it took comes back. `cached` is the K and V
    /// of the prompt cache that the share counted.
    pub(crate) fn allow(
        &self,
        experts: u64,
        cache: u64,
        cached: u64,
        now: std::time::Duration,
        holds: u64,
        over: u64,
    ) -> Option<std::time::Duration> {
        let mut books = self.books();
        books.experts_allow = experts;
        books.cache_allow = cache;
        books.cached_seen = cached;
        let mut took = None;
        if let Some((asked, level)) = books.asked
            && holds <= level
        {
            took = Some(now.saturating_sub(asked));
            books.asked = None;
        }
        if books.asked.is_none() && over > 0 {
            books.asked = Some((now, holds - over.min(holds)));
        }
        took
    }

    /// Lets the users act on their allowances: called after every look of
    /// the machine, from its thread, with none of its locks held.
    pub(crate) fn follow(self: &Arc<Self>) {
        let ram = PinnedRam { shared: self.clone() };
        let (experts, cache) = {
            let hooks = self.hooks.lock().unwrap_or_else(|e| e.into_inner());
            (hooks.experts.clone(), hooks.cache.clone())
        };
        if let Some(hook) = experts {
            hook(&ram, ram.experts_allowance());
        }
        let (held, allowance) = {
            let books = self.books();
            (books.cache_usage(), books.allowances().1)
        };
        if held > allowance {
            if let Some(hook) = cache {
                hook(&ram);
            }
            ram.sweep_checkpoints();
        }
    }
}

/// What has no room for the `short` bytes a request lacks, and what the operator can do about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lacking {
    pub what: &'static str,
    pub advice: &'static str,
}

/// The page-locked RAM of an engine and what it holds. Clones share the books.
#[derive(Clone)]
pub struct PinnedRam {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for PinnedRam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let books = self.books();
        f.debug_struct("PinnedRam")
            .field("limit", &books.limit)
            .field("used", &books.used())
            .field("follows", &self.shared.machine.is_some())
            .finish()
    }
}

impl PinnedRam {
    /// Books for at most `limit` bytes of page-locked RAM, all of which the
    /// engine may hold whatever the machine has.
    pub fn new(limit: u64) -> Self {
        Self::build(limit, None)
    }

    /// Books for at most `limit` bytes of page-locked RAM, of which the
    /// elastic users hold what `machine` lets them, look by look.
    pub fn following(limit: u64, machine: &Arc<Machine>) -> Self {
        let ram = Self::build(limit, Some(machine.clone()));
        machine.admit(&ram.shared);
        ram
    }

    fn build(limit: u64, machine: Option<Arc<Machine>>) -> Self {
        // Without a machine nothing but the limit bounds the elastic users;
        // with one they hold nothing until its first look.
        let allow = if machine.is_some() { 0 } else { u64::MAX };
        let books = Books {
            limit,
            limit_asked: limit,
            visible: u64::MAX,
            required: 0,
            context: 0,
            context_target: 0,
            context_cached: 0,
            cached_seen: 0,
            kept: Kept::default(),
            cache: 0,
            pages: 0,
            experts: 0,
            ordinary: 0,
            experts_want: 0,
            experts_floor: 0,
            experts_worth: None,
            experts_stuck: 0,
            cache_want: 0,
            place_floor: 0,
            pages_floor: 0,
            experts_allow: allow,
            cache_allow: allow,
            asked: None,
        };
        Self {
            shared: Arc::new(Shared {
                books: Mutex::new(books),
                machine,
                hooks: Mutex::new(Hooks::default()),
                live: Mutex::new(Vec::new()),
                chunks: Mutex::new(Vec::new()),
                floor_places: AtomicU32::new(2),
                devices: Mutex::new(Vec::new()),
                seat: Mutex::new(None),
                shares: AtomicBool::new(false),
                retired: AtomicBool::new(false),
            }),
        }
    }

    /// The pages of the prompt cache are locked for `devices`, one per
    /// device part, from now on.
    pub fn lock_for(&self, devices: Vec<HostDevice>) {
        *self.shared.devices.lock().unwrap_or_else(|e| e.into_inner()) = devices;
    }

    fn books(&self) -> MutexGuard<'_, Books> {
        self.shared.books()
    }

    /// The limit is `limit` from now on, for a test of full books.
    #[cfg(test)]
    pub(crate) fn set_limit(&self, limit: u64) {
        self.books().limit = limit;
    }

    /// The most the engine may lock.
    pub fn limit(&self) -> u64 {
        self.books().limit
    }

    /// The engine has gone: the machine's memory is divided without it from now on, and its tier of
    /// experts has left the pool.
    pub(crate) fn retire(&self) {
        self.shared.retired.store(true, Ordering::Release);
        let seat = self.shared.seat.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(seat);
    }

    #[cfg(test)]
    pub(crate) fn is_retired(&self) -> bool {
        self.shared.is_retired()
    }

    /// The engine shares its machine's cap ([`Machine::set_cap`]) with the other engines that
    /// share it: the models of a server that name no `ram` of their own share the server's
    /// limit. From now on it locks at most the cap, and the cap holds what its elastic users
    /// and theirs may hold together; engines with limits of their own stay outside it.
    pub fn share_the_cap(&self) {
        self.shared.shares.store(true, std::sync::atomic::Ordering::Release);
        if let Some(machine) = &self.shared.machine {
            self.shared.cap_limit(machine.cap());
            machine.claim();
        }
    }

    /// Of the limit, at most `bytes` may be memory the devices reach (the cap of their host heap on
    /// Vulkan): everything but the tier of experts keeps under it, and what of the tier does not
    /// fit there takes ordinary memory. Said once, before anything is booked.
    pub fn cap_visible(&self, bytes: u64) {
        self.books().visible = bytes;
    }

    /// The most the tier of experts may hold of the memory the devices reach; `None` where all
    /// the limit covers is that.
    pub fn experts_visible_most(&self) -> Option<u64> {
        let books = self.books();
        (books.visible < books.limit).then(|| books.experts_visible_most())
    }

    /// Bytes of the tier of experts in ordinary memory, which no device reaches.
    pub fn experts_ordinary(&self) -> u64 {
        self.books().ordinary
    }

    /// Bytes locked now, by everyone.
    pub fn used(&self) -> u64 {
        self.books().used()
    }

    /// Bytes the prompt cache holds in RAM now: its checkpoints and its
    /// pages.
    pub fn prompt_cache(&self) -> u64 {
        self.books().cache
    }

    /// Bytes of the K/V beyond VRAM that only the prompt cache holds
    /// ([`PinnedRam::set_context_cached`]).
    pub fn context_cached(&self) -> u64 {
        self.books().context_cached
    }

    /// Bytes the prompt cache's checkpoints hold now.
    pub fn checkpoints(&self) -> u64 {
        let books = self.books();
        books.cache.saturating_sub(books.pages)
    }

    /// Bytes the prompt cache's pages hold now.
    pub fn cache_pages(&self) -> u64 {
        self.books().pages
    }

    /// Bytes the tier of experts holds now.
    pub fn experts(&self) -> u64 {
        self.books().experts
    }

    /// Bytes the K/V of the context beyond VRAM holds now.
    pub fn context(&self) -> u64 {
        self.books().context
    }

    /// The K/V of the context beyond VRAM will hold `bytes` once the pieces
    /// that a step needs are locked: the elastic users' allowances leave that
    /// much from now on, so that the tier of experts gives it up and the
    /// bookings of the pieces find it free.
    pub fn set_context_target(&self, bytes: u64) {
        self.books().context_target = bytes;
    }

    /// Of the K/V of the context beyond VRAM, `bytes` hold pages that only
    /// the prompt cache holds: they rank as prompt cache, the lowest user,
    /// and give way first when memory is short (the conductor takes them
    /// off the devices, to the level on SSD or nowhere).
    pub fn set_context_cached(&self, bytes: u64) {
        self.books().context_cached = bytes;
    }

    /// Which conversations of the prompt cache rank above the tier of experts, as the cache weighed
    /// them: the tier takes of what they hold only for the slots that spare more
    /// ([`Kept::before`]), and what the machine or running sequences lack comes from the slots that
    /// spare less first.
    pub fn set_kept(&self, kept: Kept) {
        let changed = {
            let mut books = self.books();
            let shared = |kept: Kept| match kept.far + kept.own {
                0 => None,
                bytes => Some((bytes, kept.before)),
            };
            let changed = shared(books.kept) != shared(kept);
            books.kept = kept;
            changed
        };
        if changed && let Some(machine) = &self.shared.machine {
            machine.claim();
        }
    }

    /// The K and V beyond VRAM of those conversations is `bytes` now: some of it went, or a
    /// sequence took it back.
    pub(crate) fn set_kept_far(&self, bytes: u64) {
        self.books().kept.far = bytes;
    }

    /// Whether the machine or the running sequences leave less than the conversations kept above
    /// the tier hold: they are to be weighed again.
    pub(crate) fn kept_is_short(&self) -> bool {
        let books = self.books();
        let kept = books.kept_far() + books.kept.own;
        kept > books.cache_kept().min(books.cache_allow())
    }

    /// Bytes of the K/V beyond VRAM that only the prompt cache holds and that rank above the
    /// tier of experts ([`PinnedRam::set_kept`]).
    pub fn context_kept(&self) -> u64 {
        self.books().kept_far()
    }

    /// [`PinnedRam::set_kept`].
    pub fn kept(&self) -> Kept {
        self.books().kept
    }

    /// The room the limit and the machine leave the tier of experts and the prompt cache beside the
    /// prompt cache's floor.
    pub(crate) fn room_to_weigh(&self) -> u64 {
        let books = self.books();
        let limit = books.elastic_room().saturating_sub(books.cache_floor());
        let machine = (books.experts_floor())
            .saturating_add(books.experts_allow)
            .saturating_add(books.cache_allow)
            .saturating_add(books.cached_grew());
        limit.min(machine)
    }

    /// The bytes of the tier of experts whose slots spare more a step than `per_byte`, with what
    /// the tier cannot give up. `None` before the tier has measured what they spare.
    pub(crate) fn experts_above(&self, per_byte: f64) -> Option<u64> {
        let books = self.books();
        let slots = &books.experts_worth.as_ref()?.slots;
        let less: u64 = slots.iter().filter(|(_, worth)| *worth <= per_byte).map(|s| s.0).sum();
        Some(books.experts_want.saturating_sub(less).max(books.experts_floor()))
    }

    /// Seconds a byte of the experts takes from the drive, as the tier measured it.
    pub(crate) fn drive_seconds(&self) -> Option<f64> {
        self.books().experts_worth.as_ref().map(|worth| worth.drive)
    }

    /// `len` bytes of address space for the K/V of the context beyond VRAM
    /// on `device`, of which nothing is locked yet: [`ContextRegion::lock`]
    /// locks, maps and books pieces of it.
    pub fn context_region(
        &self,
        device: impl Into<HostDevice>,
        len: usize,
    ) -> Result<ContextRegion, ModelError> {
        let map = Arc::new(Mapping::new(len, "K/V beyond VRAM").map_err(ModelError::Invalid)?);
        Ok(ContextRegion { ram: self.clone(), device: device.into(), map })
    }

    pub(crate) fn book_context(&self, bytes: u64) -> Result<(), u64> {
        self.books().grow(User::Context, bytes)
    }

    pub(crate) fn release_context(&self, bytes: u64) {
        self.books().shrink(User::Context, bytes);
    }

    /// The most the tier of experts could lock now: what the limit leaves
    /// after the required users, counting what the prompt cache, which ranks
    /// below it, could give back.
    pub fn obtainable_experts(&self) -> u64 {
        let books = self.books();
        books.limit.saturating_sub(books.required + books.context + books.experts)
    }

    /// What the tier of experts may hold now: all that the limit leaves
    /// after the required memory and the floor of the prompt cache, and no
    /// more than the machine lets it have above the part it cannot work
    /// without.
    pub fn experts_allowance(&self) -> u64 {
        self.books().allowances().0
    }

    /// What the prompt cache may hold in RAM now, its checkpoints and its
    /// pages together: what the limit leaves after the required memory and
    /// all the tier of experts can use, no more than the machine lets it
    /// have above its floor, and always its floor ([`PinnedRam::want_cache`]).
    pub fn cache_allowance(&self) -> u64 {
        self.books().allowances().1
    }

    /// Says what the tier of experts can use at most and what it cannot
    /// work without, both in bytes. With a machine to follow, what is free
    /// now is the tier's to take at once.
    pub fn want_experts(&self, want: u64, floor: u64) {
        {
            let mut books = self.books();
            books.experts_want = want;
            books.experts_floor = floor.min(want);
            books.experts_stuck = 0;
        }
        if let Some(machine) = &self.shared.machine {
            machine.claim();
        }
    }

    /// What the slots of the tier of experts spare, as its steps measured it: the prompt cache
    /// weighs its conversations against it.
    pub fn set_experts_worth(&self, worth: Option<ExpertsWorth>) {
        self.books().experts_worth = worth;
    }

    /// The tier of experts is a model's in the pool of the process's expert tiers: the
    /// machine divides what the tiers of all engines may hold by the pool's rule
    /// ([`crate::expert_store::divide`]), with the hot set `seat` names as the tier's floor
    /// and its heat. The pool's line says who holds the limit when the tier's allowance falls
    /// to its floor ([`PinnedRam::who_holds`], #361).
    pub fn join_pool(&self, seat: Arc<PoolSeat>) {
        // The books keep the seat: the seat keeps them only weakly.
        let books = Arc::downgrade(&self.shared);
        seat.name_ram_holders(move || books.upgrade().map(|books| books.who_holds()));
        *self.shared.seat.lock().unwrap_or_else(|e| e.into_inner()) = Some(seat);
    }

    /// The tier of experts found nothing more to give at `floor` bytes: that
    /// is its floor until it gives up or locks a piece again (a slot that was
    /// busy may be free then), not for good.
    pub fn experts_floor(&self, floor: u64) {
        let mut books = self.books();
        books.experts_stuck = floor.min(books.experts_want);
    }

    /// Says what the prompt cache can use at most, the conductor's budget,
    /// and what it keeps whatever the machine has, all in bytes: the first
    /// checkpoint places (`place`, for a model with recurrent state) and some `pages`
    /// for a cache whose level on SSD moves state through them on its way to
    /// the drive and back. The floor is the cache's whatever the machine has,
    /// as the tier's floor is the tier's.
    pub fn want_cache(&self, want: u64, place: u64, pages: u64) {
        {
            let mut books = self.books();
            books.cache_want = want;
            books.place_floor = place;
            books.pages_floor = pages;
        }
        if let Some(machine) = &self.shared.machine {
            machine.claim();
        }
    }

    /// `hook` is called with these books and the tier's allowance after
    /// every look of the machine, from the machine's thread: the tier
    /// releases pieces or locks more to follow it. The hook is kept by the
    /// books, so it must not keep them: it is handed them.
    pub fn on_experts(&self, hook: impl Fn(&PinnedRam, u64) + Send + Sync + 'static) {
        self.shared.hooks.lock().unwrap_or_else(|e| e.into_inner()).experts = Some(Arc::new(hook));
    }

    /// `hook` is called with these books when the prompt cache holds more
    /// than its allowance ([`PinnedRam::cache_allowance`]), from the
    /// machine's thread: the conductor gives checkpoints and pages up, and
    /// the chunks of the places are released after it
    /// ([`PinnedRam::sweep_checkpoints`]).
    pub fn on_cache(&self, hook: impl Fn(&PinnedRam) + Send + Sync + 'static) {
        self.shared.hooks.lock().unwrap_or_else(|e| e.into_inner()).cache = Some(Arc::new(hook));
    }

    /// What locks the pieces of the tier of experts: each piece is booked
    /// here, locked for `device`, and gives its booking back when its lock
    /// is dropped.
    pub fn expert_pieces(&self, device: impl Into<HostDevice>) -> Box<dyn Locker> {
        Box::new(ExpertPieces { ram: self.clone(), device: device.into() })
    }

    /// Books `bytes` for `user`, or says why the limit has no room for them
    /// (`what` names them).
    fn book(&self, user: User, bytes: u64, what: &str) -> Result<(), String> {
        let mut books = self.books();
        books.grow(user, bytes).map_err(|_| books.refusal(bytes, what))
    }

    pub(crate) fn book_experts(&self, bytes: u64) -> Result<(), String> {
        let mut books = self.books();
        books
            .grow(User::Experts, bytes)
            .map_err(|_| books.refusal(bytes, "the tier of experts"))?;
        books.experts_stuck = 0;
        Ok(())
    }

    /// Books a piece of the tier in ordinary memory, where the devices' memory has a cap below
    /// the limit.
    fn book_ordinary(&self, bytes: u64) -> Result<(), String> {
        let mut books = self.books();
        if books.visible >= books.limit {
            return Err(books.refusal(bytes, "the tier of experts"));
        }
        books
            .grow(User::Ordinary, bytes)
            .map_err(|_| books.refusal(bytes, "the tier of experts"))?;
        books.experts_stuck = 0;
        Ok(())
    }

    pub(crate) fn release_experts(&self, bytes: u64) {
        self.unbook_experts(User::Experts, bytes);
    }

    fn unbook_experts(&self, user: User, bytes: u64) {
        let mut books = self.books();
        books.shrink(user, bytes);
        books.experts_stuck = 0;
    }

    /// Books `bytes` for what the executor cannot run without.
    pub(crate) fn require(&self, bytes: u64) -> Result<(), RuntimeError> {
        self.book(User::Required, bytes, "the buffers the engine needs to run")
            .map_err(RuntimeError::Pinned)
    }

    /// Books `bytes` of page-locked memory that a measurement at load holds for a moment
    /// (the probe of experts read in RAM, #219), or says why the limit has no room for them.
    /// The bytes go back when the booking is dropped, after the memory is free.
    pub fn book_for_a_moment(&self, bytes: u64, what: &str) -> Result<MomentBooking, String> {
        self.book(User::Required, bytes, what)?;
        Ok(MomentBooking(Booking { ram: self.clone(), user: Booked::Required, bytes }))
    }

    /// Books `bytes` for the prompt cache, or says why the limit has no
    /// room for them.
    fn book_cache(&self, bytes: u64, what: &str) -> Result<(), String> {
        self.book(User::Cache, bytes, what)
    }

    pub(crate) fn book_checkpoints(&self, bytes: u64) -> Result<(), ModelError> {
        // A lack of room, not an invalid request: the request that needs the place ends with
        // its memory named, and the model stays up (#305).
        self.book_cache(bytes, "checkpoints").map_err(ModelError::NoRoom)
    }

    /// Locks `bytes` of RAM for `device` on behalf of the checkpoint cache,
    /// or says who holds the memory that the limit does not leave; without a
    /// device (an executor that has none) the bytes are ordinary memory,
    /// booked all the same. The bytes are booked until the chunk is dropped.
    pub fn lock_checkpoints(
        &self,
        device: Option<&HostDevice>,
        bytes: usize,
    ) -> Result<LockedChunk, ModelError> {
        self.book_checkpoints(bytes as u64)?;
        // Booked from here on: a chunk that cannot be locked gives the
        // booking back as it is dropped.
        let booking = Booking { ram: self.clone(), user: Booked::Checkpoints, bytes: bytes as u64 };
        let mut chunk = LockedChunk { memory: None, booking: Some(booking) };
        chunk.memory = Some(match device {
            // The device of the part whose checkpoints they are is the only one that copies
            // them: its own memory (an import costs RADV's every submission, #182).
            Some(device) => ChunkMemory::Locked(device.pinned_for_device(bytes)?),
            None => ChunkMemory::Plain(Aligned::new(bytes), bytes),
        });
        Ok(chunk)
    }

    pub(crate) fn release_checkpoints(&self, bytes: u64) {
        self.books().shrink(User::Cache, bytes);
    }

    /// One device share of a page of the prompt cache in RAM: `bytes` (at
    /// least; padded to a block of direct I/O) for device part `part`,
    /// booked, and page-locked when the books know the devices. `Err` when
    /// the limit has no room or the memory cannot be locked.
    pub fn cache_buffer(&self, part: usize, bytes: usize) -> Result<CacheBuffer, String> {
        let len = ares_store::padded(bytes.max(1));
        self.book_cache(len as u64, "pages")?;
        self.books().pages += len as u64;
        let device = {
            let devices = self.shared.devices.lock().unwrap_or_else(|e| e.into_inner());
            devices.get(part).or(devices.first()).cloned()
        };
        // Booked from here on: a buffer that cannot be locked gives the
        // booking back as it is dropped.
        let booking = Booking { ram: self.clone(), user: Booked::Pages, bytes: len as u64 };
        let mut buffer =
            CacheBuffer { memory: CacheMemory::Plain(None), booking: Some(booking), len };
        buffer.memory = match device {
            // The part's device is the only one that copies its share of a page (#182).
            Some(device) => {
                CacheMemory::Locked(device.pinned_for_device(len).map_err(|e| e.to_string())?)
            }
            None => CacheMemory::Plain(Some(Aligned::new(len))),
        };
        Ok(buffer)
    }

    fn release_cache_pages(&self, bytes: u64) {
        let mut books = self.books();
        books.pages = books.pages.saturating_sub(bytes);
        books.shrink(User::Cache, bytes);
    }

    /// The places of a device part's checkpoints: `capacity` places of
    /// `bytes` each, locked on `device` in chunks of at least `chunk` bytes
    /// as they come into use, and released again when the checkpoints must
    /// give memory back and the conductor has none in a chunk. Without a
    /// device (the host executor) the chunks are ordinary memory, booked and
    /// given back the same way.
    pub fn place_chunks(
        &self,
        device: Option<&HostDevice>,
        bytes: u64,
        capacity: u32,
        chunk: usize,
    ) -> Arc<PlaceChunks> {
        let bytes = bytes as usize;
        let per_chunk = chunk.checked_div(bytes).unwrap_or(1).max(1) as u32;
        let chunks = Arc::new(PlaceChunks {
            ram: self.clone(),
            device: device.cloned(),
            bytes,
            capacity,
            per_chunk,
            chunks: Mutex::new(Vec::new()),
        });
        let mut all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|chunks| chunks.strong_count() > 0);
        all.push(Arc::downgrade(&chunks));
        chunks
    }

    /// The first `places` checkpoint places are the prompt cache's floor, which lie in a chunk of
    /// their own ([`PlaceChunks`]). Before any place is used.
    pub(crate) fn keep_places(&self, places: u32) {
        self.shared.floor_places.store(places.max(1), Ordering::Release);
    }

    fn floor_places(&self) -> u32 {
        self.shared.floor_places.load(Ordering::Acquire)
    }

    /// The conductor says whether checkpoint place `place` is in use. A
    /// place that is not may lose its memory; one that is keeps it. The
    /// conductor calls this between steps only, so that no copy of a step
    /// that is running reads or writes a place it calls unused.
    pub fn place_live(&self, place: u32, live: bool) {
        let mut places = self.shared.live.lock().unwrap_or_else(|e| e.into_inner());
        if places.len() <= place as usize {
            places.resize(place as usize + 1, false);
        }
        places[place as usize] = live;
    }

    /// Whether the conductor has checkpoint place `place` in use.
    pub(crate) fn place_is_live(&self, place: u32) -> bool {
        let places = self.shared.live.lock().unwrap_or_else(|e| e.into_inner());
        places.get(place as usize).copied().unwrap_or(false)
    }

    /// The bytes the devices would lock when checkpoint place `place` is
    /// used next: the chunks it lies in that are not locked now, on every
    /// device part. 0 for a place whose memory is there, and for books
    /// whose places nobody books when they are first used (no
    /// [`PinnedRam::place_chunks`]).
    pub(crate) fn place_lock(&self, place: u32) -> u64 {
        self.places_lock(&[place])
    }

    /// The bytes the devices would lock when all of `places` are used next:
    /// the chunks they lie in that are not locked now, each once however many
    /// of the places lie in it, on every device part.
    pub(crate) fn places_lock(&self, places: &[u32]) -> u64 {
        let tables: Vec<Arc<PlaceChunks>> = {
            let all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
            all.iter().filter_map(Weak::upgrade).collect()
        };
        tables
            .iter()
            .map(|table| {
                let chunks = table.chunks.lock().unwrap_or_else(|e| e.into_inner());
                let mut new: Vec<usize> = places
                    .iter()
                    .filter(|place| **place < table.capacity)
                    .map(|place| table.chunk_of(*place))
                    .filter(|index| !matches!(chunks.get(*index), Some(Some(_))))
                    .collect();
                new.sort_unstable();
                new.dedup();
                new.iter().map(|index| table.chunk_bytes(*index)).sum::<u64>()
            })
            .sum()
    }

    /// The bytes the chunks of `places` take on every device part, each chunk
    /// once however many of the places lie in it, locked or not: what the
    /// books hold for those places once they are used. `None` for books whose
    /// places nobody books in chunks (no [`PinnedRam::place_chunks`]).
    pub(crate) fn places_held(&self, places: &[u32]) -> Option<u64> {
        self.chunk_use(places.iter().copied()).map(|chunks| chunks.held())
    }

    /// Which places' memory goes back together: a number for the chunk of `place` on the device
    /// part whose places are largest. `None` where each of those has a chunk of its own.
    pub(crate) fn chunk_of_place(&self) -> Option<impl Fn(u32) -> usize + use<>> {
        let all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
        let largest = all.iter().filter_map(Weak::upgrade).max_by_key(|part| part.bytes)?;
        (largest.per_chunk > 1).then_some(move |place| largest.chunk_of(place))
    }

    /// The chunks `places` lie in on every device part, to count what they
    /// hold and what one more place would add, each in one look per part
    /// ([`ChunkUse`]). `None` for books whose places nobody books in chunks
    /// (no [`PinnedRam::place_chunks`]).
    pub(crate) fn chunk_use(&self, places: impl IntoIterator<Item = u32>) -> Option<ChunkUse> {
        let tables: Vec<(Arc<PlaceChunks>, Vec<bool>)> = {
            let all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
            (all.iter().filter_map(Weak::upgrade))
                .map(|table| {
                    let chunks = match table.capacity {
                        0 => 0,
                        capacity => table.chunk_of(capacity - 1) + 1,
                    };
                    (table, vec![false; chunks])
                })
                .collect()
        };
        if tables.is_empty() {
            return None;
        }
        let mut chunks = ChunkUse { tables, held: 0 };
        for place in places {
            chunks.add(place);
        }
        Some(chunks)
    }

    /// The limit and who holds it now, for a message.
    pub fn who_holds(&self) -> String {
        self.shared.who_holds()
    }

    /// What the machine has available past its headroom; `None` when it does not say.
    pub(crate) fn spare_of_the_machine(&self) -> Option<u64> {
        let machine = self.shared.machine.as_ref()?;
        Some(machine.available()?.saturating_sub(machine.headroom()))
    }

    /// The bytes of memory the devices reach that the limit leaves unbooked now.
    pub fn unbooked(&self) -> u64 {
        let books = self.books();
        let visible = books.visible.saturating_sub(books.used_visible());
        books.limit.saturating_sub(books.used()).min(visible)
    }

    /// Of the `short` bytes that a booking of memory the devices reach lacks, those that the limit
    /// of all memory lacks too. The others are the cap's alone ([`PinnedRam::cap_visible`]):
    /// ordinary memory the tier gives back is no help with them.
    pub fn short_of_limit(&self, short: u64) -> u64 {
        let books = self.books();
        let room = books.limit.saturating_sub(books.used());
        let visible = books.visible.saturating_sub(books.used_visible());
        short.saturating_sub(room.saturating_sub(visible))
    }

    /// What lacks the `short` bytes of memory the devices reach: the limit, or the cap of the
    /// devices' host heap alone ([`PinnedRam::short_of_limit`]), where more `--ram` is no help.
    pub fn lacking(&self, short: u64) -> Lacking {
        if self.short_of_limit(short) == 0 {
            Lacking {
                what: "the RAM the devices can reach (the cap of their host heap)",
                advice: "start the server with a smaller --context or a smaller --parallel; more \
                         --ram is no help here",
            }
        } else {
            Lacking {
                what: "the engine's RAM limit (--ram)",
                advice: "start the server with more --ram",
            }
        }
    }

    /// Locks the chunks that checkpoint places `places` lie in on every device
    /// part, where they are not locked: the places the copies of a step or a
    /// transfer use, locked before it runs (page-locked memory does not change
    /// inside a step, see [`ares_cuda::gate`]). The conductor has made room in
    /// the limit for them. Every place is tried; the first that could not be
    /// locked is the error.
    pub(crate) fn hold_places(&self, places: &[u32]) -> Result<(), ModelError> {
        if places.is_empty() {
            return Ok(());
        }
        let tables: Vec<Arc<PlaceChunks>> = {
            let all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
            all.iter().filter_map(Weak::upgrade).collect()
        };
        let mut first = Ok(());
        for table in &tables {
            for place in places.iter().filter(|place| **place < table.capacity) {
                if let (Err(error), Ok(())) = (table.pointer(*place), &first) {
                    first = Err(error);
                }
            }
        }
        first
    }

    /// Releases chunks of checkpoint places in which the conductor has no
    /// checkpoint, until the prompt cache holds no more than its allowance.
    /// Returns the bytes released. A chunk is freed and unbooked at once when
    /// no step runs, else when the step ends ([`LockedChunk`]).
    pub fn sweep_checkpoints(&self) -> u64 {
        self.sweep_checkpoints_to(self.cache_allowance())
    }

    /// Releases every chunk of checkpoint places in which the conductor has no
    /// checkpoint, whatever the allowance: the prompt cache gives way to the K
    /// and V of running sequences ([`crate::cache::Cache::give_way`]), and the
    /// places it gave up are what they wait for. Until 2026-12-06 it swept to the
    /// allowance, and a cache within its allowance kept the chunks of the places
    /// it had just given up locked, so the K and V found no room and a request
    /// ended (#197: 14 places of 63.1 MiB of the 35B at `--ram 15G`). Returns the
    /// bytes released.
    pub(crate) fn release_unused_checkpoints(&self) -> u64 {
        self.sweep_checkpoints_to(0)
    }

    /// [`PinnedRam::sweep_checkpoints`] down to `allowance`, which the prompt
    /// cache's usage is held to: its places, its pages and the K and V beyond VRAM
    /// that only it holds, as the allowance counts them.
    fn sweep_checkpoints_to(&self, allowance: u64) -> u64 {
        let tables: Vec<Arc<PlaceChunks>> = {
            let all = self.shared.chunks.lock().unwrap_or_else(|e| e.into_inner());
            all.iter().filter_map(Weak::upgrade).collect()
        };
        // A place in use whose chunk is not locked yet (its save waits for the
        // next record) locks it then: that memory counts as held now, so that a
        // chunk of free places is not kept in its stead (#101: the request's end
        // state, saved with the next record, locked a second chunk beside the one
        // the sweep had kept under the allowance).
        let coming: u64 = tables
            .iter()
            .map(|table| {
                // In the order of the loop below: the chunks, then the places in use.
                let chunks = table.chunks.lock().unwrap_or_else(|e| e.into_inner());
                let live = self.shared.live.lock().unwrap_or_else(|e| e.into_inner());
                let mut unlocked: Vec<usize> = (live.iter().enumerate())
                    .filter(|(place, used)| **used && (*place as u32) < table.capacity)
                    .map(|(place, _)| table.chunk_of(place as u32))
                    .filter(|index| !matches!(chunks.get(*index), Some(Some(_))))
                    .collect();
                unlocked.sort_unstable();
                unlocked.dedup();
                unlocked.iter().map(|index| table.chunk_bytes(*index)).sum::<u64>()
            })
            .sum();
        let mut held = self.books().cache_usage() + coming;
        let mut freed = Vec::new();
        for table in &tables {
            let mut chunks = table.chunks.lock().unwrap_or_else(|e| e.into_inner());
            let live = self.shared.live.lock().unwrap_or_else(|e| e.into_inner());
            for index in (0..chunks.len()).rev() {
                if held <= allowance {
                    break;
                }
                let (first, places) = table.chunk_places(index);
                let in_use =
                    live.iter().skip(first as usize).take(places as usize).any(|used| *used);
                if in_use {
                    continue;
                }
                if let Some(chunk) = chunks[index].take() {
                    held = held.saturating_sub(chunk.len() as u64);
                    freed.push(chunk);
                }
            }
        }
        // Unlocking takes time and books the bytes back: outside the locks.
        freed.iter().map(|chunk| chunk.len() as u64).sum()
    }
}

/// Address space of the process, unmapped when the last user of it is gone:
/// the range of a [`ContextRegion`], which takes memory only where it is locked, or a piece of
/// ordinary memory of the tier of experts ([`Ordinary`]).
struct Mapping {
    base: *mut libc::c_void,
    len: usize,
}

// SAFETY: the mapping is plain memory; who touches which part of it is the
// business of the region's owner.
unsafe impl Send for Mapping {}
// SAFETY: as above; the mapping itself never changes after it is made.
unsafe impl Sync for Mapping {}

impl Mapping {
    /// `len` bytes of address space for `what`.
    fn new(len: usize, what: &str) -> Result<Self, String> {
        let len = len.max(1).next_multiple_of(4096);
        // SAFETY: an anonymous mapping of fresh address space.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(format!(
                "no address space for {len} bytes of {what}: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self { base, len })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the range is the one `mmap` returned, and every lock on it
        // is gone: each holds the mapping.
        unsafe { libc::munmap(self.base, self.len) };
    }
}

/// Address space for the K/V of the context beyond VRAM on one device: pages
/// of K and V that the device reads and writes over its link. Pieces of it
/// are locked, mapped for the device and booked as they come into use
/// ([`ContextRegion::lock`]); the rest takes no memory.
pub struct ContextRegion {
    ram: PinnedRam,
    device: HostDevice,
    map: Arc<Mapping>,
}

impl std::fmt::Debug for ContextRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContextRegion").field("len", &self.map.len).finish_non_exhaustive()
    }
}

/// What a piece of a [`ContextRegion`] lacks: the bytes the limit would have
/// to take from others before the piece can be booked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextShort(pub u64);

impl ContextRegion {
    /// Where the region starts for the device: the host address, which a
    /// device with unified addressing reads registered memory at.
    pub fn base(&self) -> DevicePtr {
        DevicePtr::NULL.offset(self.map.base as u64)
    }

    /// The bytes of address space.
    pub fn len(&self) -> usize {
        self.map.len
    }

    pub fn is_empty(&self) -> bool {
        self.map.len == 0
    }

    /// Books, locks and maps `len` bytes at `at` (whole pages of the
    /// region). `Err(Ok(short))` when the limit has no room for them now
    /// (the tier of experts may give it up), `Err(Err(_))` when the
    /// device cannot take them, or is a CUDA device that reads them at
    /// another address than the host's (CUDA's kernels read the region as
    /// one range; a Vulkan device reads each piece at an address of its own,
    /// [`ContextLock::device_ptr`], through a table: `ares_gpu::FarTable`).
    pub fn lock(
        &self,
        at: usize,
        len: usize,
    ) -> Result<ContextLock, Result<ContextShort, ModelError>> {
        if !at.is_multiple_of(4096) || !len.is_multiple_of(4096) || at + len > self.map.len {
            return Err(Err(ModelError::Invalid(format!(
                "a piece of {len} bytes at {at} of a region of {} bytes",
                self.map.len
            ))));
        }
        if !self.device.imports_host_pages() {
            // A device that takes no host pages has memory of its own for the piece (#438).
            let mut locks = self.lock_piece(&[(at, len)])?;
            return Ok(locks.pop().expect("a lock for the one span"));
        }
        self.ram.book_context(len as u64).map_err(|short| Ok(ContextShort(short)))?;
        // From here on the booking goes back when the lock is dropped, or here.
        let booking = Booking { ram: self.ram.clone(), user: Booked::Context, bytes: len as u64 };
        // SAFETY: the range is whole pages inside the mapping, which the lock
        // keeps alive.
        let ptr = unsafe { self.map.base.cast::<u8>().add(at) };
        // SAFETY: as above.
        let (registration, device) =
            unsafe { self.device.mapped(ptr, len) }.map_err(|e| Err(e.into()))?;
        if matches!(self.device, HostDevice::Cuda(_)) && device.as_raw() != ptr as u64 {
            return Err(Err(ModelError::Invalid(format!(
                "{} reads page-locked host memory at another address than the host's: \
                 K/V beyond VRAM is not built for it",
                self.device.name()
            ))));
        }
        Ok(ContextLock {
            memory: LockMemory::Pages {
                registration: Some(registration),
                booking: Some(booking),
                map: self.map.clone(),
                ptr,
            },
            device,
            len,
        })
    }

    /// Whether the device takes the region's own pages where they lie ([`ContextRegion::lock`]
    /// locks them): not on AMD's Vulkan drivers, which take only memory they allocate
    /// themselves ([`ContextRegion::lock_piece`], #438).
    pub fn in_place(&self) -> bool {
        self.device.imports_host_pages()
    }

    /// For a device that takes no host pages: books the spans' bytes together and allocates
    /// them as one piece of the driver's memory (zeroed), with a lock for each span at the
    /// address the device reads it. The region's own pages are not used; the spans (`(at, len)`
    /// whole pages of the region) only say how much each lock holds. The memory is freed and
    /// unbooked once every lock of the piece is dropped, where no step runs. `Err(Ok(short))`
    /// when the limit has no room for the piece now, or the driver has none (the tier of experts
    /// may give memory up, as for [`ContextRegion::lock`]).
    pub fn lock_piece(
        &self,
        spans: &[(usize, usize)],
    ) -> Result<Vec<ContextLock>, Result<ContextShort, ModelError>> {
        if self.device.imports_host_pages() {
            return Err(Err(ModelError::Invalid(format!(
                "{} takes host pages in place: lock them one by one",
                self.device.name()
            ))));
        }
        let (total, insides) =
            piece_offsets(spans, self.map.len).map_err(|e| Err(ModelError::Invalid(e)))?;
        self.ram.book_context(total as u64).map_err(|short| Ok(ContextShort(short)))?;
        // From here on the booking goes back when the memory is freed, or here.
        let booking = Booking { ram: self.ram.clone(), user: Booked::Context, bytes: total as u64 };
        // Zeroed: the slots of far pages that no page owns yet are read as any others are.
        let (memory, base) = match self.device.allocated(total, true) {
            Ok(allocated) => allocated,
            Err(e) if e.is_no_room() => return Err(Ok(ContextShort(total as u64))),
            Err(e) => return Err(Err(e.into())),
        };
        let piece = Arc::new(Allocated { held: Some((memory, booking)) });
        Ok(spans
            .iter()
            .zip(&insides)
            .map(|((_, len), inside)| ContextLock {
                memory: LockMemory::Allocated(Some(piece.clone())),
                device: base.offset(*inside),
                len: *len,
            })
            .collect())
    }
}

/// The bytes of a piece of the driver's memory that holds `spans` (`(at, len)`: whole pages of a
/// region of `region` bytes) one after the other, and where each starts in it.
fn piece_offsets(spans: &[(usize, usize)], region: usize) -> Result<(usize, Vec<u64>), String> {
    let mut total = 0usize;
    let mut insides = Vec::with_capacity(spans.len());
    for (at, len) in spans {
        if *len == 0 || !at.is_multiple_of(4096) || !len.is_multiple_of(4096) || at + len > region {
            return Err(format!("a piece of {len} bytes at {at} of a region of {region} bytes"));
        }
        insides.push(total as u64);
        total += len;
    }
    if total == 0 {
        return Err("a piece of no bytes".into());
    }
    Ok((total, insides))
}

/// The driver's memory of one piece of a [`ContextRegion`] on a device that takes no host
/// pages, shared by the locks of the piece: freed and then unbooked when the last is dropped,
/// where no step runs.
struct Allocated {
    held: Option<(HostPinned, Booking)>,
}

impl Drop for Allocated {
    fn drop(&mut self) {
        if let Some(held) = self.held.take() {
            ares_cuda::gate::retire(held);
        }
    }
}

/// A locked piece of a [`ContextRegion`]: unlocked, returned to the system and
/// unbooked when dropped, in that order, where no step runs (at once between
/// steps, else when the step ends: [`ares_cuda::gate::retire`]).
pub struct ContextLock {
    memory: LockMemory,
    /// Where the device reads and writes the piece.
    device: DevicePtr,
    len: usize,
}

/// What a [`ContextLock`] holds.
enum LockMemory {
    /// Pages of the region, locked in place for the device.
    Pages {
        registration: Option<HostLock>,
        booking: Option<Booking>,
        map: Arc<Mapping>,
        ptr: *mut u8,
    },
    /// A share of the memory the driver allocated for a piece ([`ContextRegion::lock_piece`]).
    Allocated(Option<Arc<Allocated>>),
}

// SAFETY: the lock is a token for memory that only its owner's kernels touch.
unsafe impl Send for ContextLock {}

impl std::fmt::Debug for ContextLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContextLock").field("len", &self.len).finish_non_exhaustive()
    }
}

impl ContextLock {
    pub fn len(&self) -> usize {
        self.len
    }

    /// Where the device reads and writes the piece: its host address on CUDA, the address of
    /// its import on Vulkan.
    pub fn device_ptr(&self) -> DevicePtr {
        self.device
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ContextLock {
    fn drop(&mut self) {
        match &mut self.memory {
            LockMemory::Pages { registration, booking, map, ptr } => {
                // Unlocked first (locked pages cannot be given back), then given back
                // to the system, then unbooked: a tuple drops its fields in order.
                let discard = Discard { _map: map.clone(), ptr: *ptr, len: self.len };
                ares_cuda::gate::retire((registration.take(), discard, booking.take()));
            }
            // The memory goes with the last lock of its piece (`Allocated::drop`).
            LockMemory::Allocated(piece) => drop(piece.take()),
        }
    }
}

/// Pages of a mapping that go back to the system when this is dropped (they
/// must not be locked any more by then).
struct Discard {
    _map: Arc<Mapping>,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the range is plain memory of the mapping, which this holds, and only
// its owner gives it back.
unsafe impl Send for Discard {}

impl Drop for Discard {
    fn drop(&mut self) {
        // SAFETY: the range is whole pages inside the mapping, which this
        // holds, and nothing reads the piece any more.
        unsafe { libc::madvise(self.ptr.cast(), self.len, libc::MADV_DONTNEED) };
    }
}

/// Who a [`Booking`] is for.
#[derive(Clone, Copy, Debug)]
enum Booked {
    Required,
    Context,
    Experts,
    Ordinary,
    Checkpoints,
    Pages,
}

/// Bytes of the books that go back when this is dropped: after the memory
/// they stand for is free, so that the books never count less than is locked.
struct Booking {
    ram: PinnedRam,
    user: Booked,
    bytes: u64,
}

impl Drop for Booking {
    fn drop(&mut self) {
        match self.user {
            Booked::Required => self.ram.books().shrink(User::Required, self.bytes),
            Booked::Context => self.ram.release_context(self.bytes),
            Booked::Experts => self.ram.release_experts(self.bytes),
            Booked::Ordinary => self.ram.unbook_experts(User::Ordinary, self.bytes),
            Booked::Checkpoints => self.ram.release_checkpoints(self.bytes),
            Booked::Pages => self.ram.release_cache_pages(self.bytes),
        }
    }
}

/// Bytes [`PinnedRam::book_for_a_moment`] booked; they go back when this is dropped.
pub struct MomentBooking(Booking);

impl std::fmt::Debug for MomentBooking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MomentBooking({} bytes)", self.0.bytes)
    }
}

/// Locks pieces of the tier of experts for a device and books them.
/// Locks `len` bytes at `ptr` for `device`: on CUDA mapped for the devices at their host
/// addresses (the devices that read misses where they lie in RAM read the tier there,
/// `expert_store/far.rs`, #219); on Vulkan registered for copies (no device reads RAM in place
/// there).
///
/// # Safety
///
/// That of the registration: `ptr` valid for `len` bytes until the lock is dropped.
pub(crate) unsafe fn lock_for_device(
    device: &HostDevice,
    ptr: *mut u8,
    len: usize,
    what: &str,
) -> Result<HostLock, StoreError> {
    match device {
        HostDevice::Cuda(_) => {
            // SAFETY: the caller's.
            let (lock, at) = unsafe { device.mapped(ptr, len)? };
            if at.as_raw() != ptr as u64 {
                return Err(StoreError::Plan(format!(
                    "the device maps the {what} at {:#x}, not at its host address {ptr:p}",
                    at.as_raw()
                )));
            }
            Ok(lock)
        }
        // SAFETY: the caller's.
        HostDevice::Vulkan(_) => Ok(unsafe { device.register(ptr, len, false)? }),
    }
}

/// What holds a piece of host memory that a device reaches.
pub(crate) enum PieceHold {
    /// The process's own pages, locked in place for the device.
    Locked { _lock: HostLock },
    /// Memory the driver allocated for the host (a device that takes no host pages, #438),
    /// freed when this is dropped.
    Owned { _memory: HostPinned },
    /// Ordinary memory of the process, which no device reaches.
    Ordinary { _memory: ordinary::Ordinary },
}

/// Makes `len` bytes at `ptr` reachable by `device`: locked in place where the device takes host
/// pages ([`lock_for_device`]), otherwise memory of its own that the driver allocates (the pages
/// are not touched, and `ptr` is not used), at the address the second part gives. The driver's
/// refusal for lack of memory is [`StoreError::NoRoom`]: a piece is then not taken, and the tier
/// stays as it is.
///
/// # Safety
///
/// That of the registration where the device takes host pages: `ptr` valid for `len` bytes
/// until the hold is dropped.
pub(crate) unsafe fn lock_piece(
    device: &HostDevice,
    ptr: *mut u8,
    len: usize,
    what: &str,
) -> Result<(PieceHold, Option<NonNull<u8>>), StoreError> {
    if device.imports_host_pages() {
        // SAFETY: the caller's.
        return match unsafe { lock_for_device(device, ptr, len, what) } {
            Ok(lock) => Ok((PieceHold::Locked { _lock: lock }, None)),
            Err(e) if refused_for_room(&e) => Err(no_room(len, what, &e)),
            Err(e) => Err(e),
        };
    }
    // Not zeroed: the tier's slots are written (read from the file or copied down from VRAM)
    // before anything reads them.
    match device.allocated(len, false) {
        Ok((mut memory, _)) => {
            let at = NonNull::new(memory.as_mut_ptr())
                .ok_or_else(|| StoreError::Plan(format!("the driver mapped the {what} at null")))?;
            Ok((PieceHold::Owned { _memory: memory }, Some(at)))
        }
        Err(e) if e.is_no_room() => Err(no_room(len, what, &e)),
        Err(e) => Err(e.into()),
    }
}

/// Whether a Vulkan driver refused an import because its heap is full: a piece is then not taken,
/// as where the driver allocates it. (On CUDA a lock that fails is an error, as ever.)
fn refused_for_room(error: &StoreError) -> bool {
    matches!(error, StoreError::Vulkan(e) if e.is_out_of_memory())
}

fn no_room(len: usize, what: &str, error: &dyn std::fmt::Display) -> StoreError {
    StoreError::NoRoom(format!(
        "the driver has no room for {} of the {what}: {error}",
        Bytes(len as u64)
    ))
}

struct ExpertPieces {
    ram: PinnedRam,
    device: HostDevice,
}

impl Locker for ExpertPieces {
    unsafe fn lock(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError> {
        // Under a cap the tier leaves the prompt cache's part of the devices' memory free.
        if let Some(most) = self.ram.experts_visible_most()
            && self.ram.experts() - self.ram.experts_ordinary() + len as u64 > most
        {
            let books = self.ram.books();
            return Err(StoreError::NoRoom(books.refusal(len as u64, "the tier of experts")));
        }
        self.ram.book_experts(len as u64).map_err(StoreError::NoRoom)?;
        // Given back as it is dropped when the lock fails.
        let booking = Booking { ram: self.ram.clone(), user: Booked::Experts, bytes: len as u64 };
        // Mapped for the devices: those that read the misses where they lie in RAM read
        // the tier at its host addresses (`expert_store/far.rs`, #219). A device that takes no
        // host pages has memory of its own for the piece (#438).
        // SAFETY: the caller's contract is that of the lock.
        let (hold, at) = unsafe { lock_piece(&self.device, ptr, len, "tier of experts")? };
        let piece = Box::new(ExpertPiece(Some((hold, booking))));
        Ok(match at {
            Some(at) => Locked::elsewhere(piece, at),
            None => Locked::here(piece),
        })
    }

    unsafe fn lock_ordinary(&mut self, ptr: *mut u8, len: usize) -> Result<Locked, StoreError> {
        self.ram.book_ordinary(len as u64).map_err(StoreError::NoRoom)?;
        let booking = Booking { ram: self.ram.clone(), user: Booked::Ordinary, bytes: len as u64 };
        let place = self.in_place().then(|| NonNull::new(ptr)).flatten();
        // SAFETY: the caller's contract: whole pages of the region, which nothing uses yet.
        let memory = unsafe { Ordinary::take(place, len) }.map_err(StoreError::NoRoom)?;
        let at = memory.at();
        let piece = PieceHold::Ordinary { _memory: memory };
        let piece = Box::new(ExpertPiece(Some((piece, booking))));
        Ok(match place {
            Some(_) => Locked::here(piece),
            None => Locked::elsewhere(piece, at),
        })
    }

    fn in_place(&self) -> bool {
        self.device.imports_host_pages()
    }
}

/// A locked piece of the tier of experts: unlocked (or its memory freed) and then unbooked when
/// it is dropped, where no step runs.
struct ExpertPiece(Option<(PieceHold, Booking)>);

impl Drop for ExpertPiece {
    fn drop(&mut self) {
        if let Some(lock) = self.0.take() {
            ares_cuda::gate::retire(lock);
        }
    }
}

/// Page-locked memory booked for the checkpoint cache; the booking ends with
/// the chunk, once its memory is freed (where no step runs).
pub struct LockedChunk {
    /// Both `Some` until the chunk is dropped.
    memory: Option<ChunkMemory>,
    booking: Option<Booking>,
}

/// The memory of a [`LockedChunk`].
enum ChunkMemory {
    Locked(HostPinned),
    /// Ordinary memory of an executor without devices, and its length.
    Plain(Aligned, usize),
}

impl std::fmt::Debug for LockedChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockedChunk").field("len", &self.len()).finish()
    }
}

impl LockedChunk {
    fn memory(&self) -> &ChunkMemory {
        self.memory.as_ref().expect("a chunk holds its memory until it is dropped")
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        match self.memory.as_mut().expect("a chunk holds its memory until it is dropped") {
            ChunkMemory::Locked(buffer) => buffer.as_mut_ptr(),
            ChunkMemory::Plain(buffer, _) => buffer.as_mut_ptr(),
        }
    }

    pub fn len(&self) -> usize {
        match self.memory() {
            ChunkMemory::Locked(buffer) => buffer.len(),
            ChunkMemory::Plain(_, len) => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for LockedChunk {
    fn drop(&mut self) {
        let booking = self.booking.take();
        match self.memory.take() {
            // Freed, then unbooked, where no step runs.
            Some(ChunkMemory::Locked(buffer)) => ares_cuda::gate::retire((Some(buffer), booking)),
            Some(ChunkMemory::Plain(..)) | None => drop(booking),
        }
    }
}

/// One device share of a page of the prompt cache in RAM. See
/// [`PinnedRam::cache_buffer`]. Its bytes go back to the books when it is
/// dropped.
pub struct CacheBuffer {
    memory: CacheMemory,
    /// `Some` until the buffer is dropped.
    booking: Option<Booking>,
    len: usize,
}

enum CacheMemory {
    Locked(HostPinned),
    /// Ordinary memory; `None` only while the buffer is being made.
    Plain(Option<Aligned>),
}

impl std::fmt::Debug for CacheBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let locked = matches!(self.memory, CacheMemory::Locked(_));
        f.debug_struct("CacheBuffer").field("len", &self.len).field("locked", &locked).finish()
    }
}

impl std::ops::Deref for CacheBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.memory {
            CacheMemory::Locked(buffer) => buffer,
            CacheMemory::Plain(Some(buffer)) => buffer,
            CacheMemory::Plain(None) => &[],
        }
    }
}

impl std::ops::DerefMut for CacheBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.memory {
            CacheMemory::Locked(buffer) => buffer,
            CacheMemory::Plain(Some(buffer)) => buffer,
            CacheMemory::Plain(None) => &mut [],
        }
    }
}

impl Drop for CacheBuffer {
    fn drop(&mut self) {
        let booking = self.booking.take();
        match std::mem::replace(&mut self.memory, CacheMemory::Plain(None)) {
            // Freed, then unbooked, where no step runs.
            CacheMemory::Locked(buffer) => ares_cuda::gate::retire((buffer, booking)),
            CacheMemory::Plain(_) => drop(booking),
        }
    }
}

/// The chunks of checkpoint places that some places lie in, on every device
/// part, and the bytes those chunks take, locked or not: what the books hold
/// for the places once they are used ([`PinnedRam::chunk_use`]). Adding a
/// place, or asking what it would add or lock, is one look per device part,
/// so the cache counts its places in time linear in their number (until
/// 2026-12-04 it sorted the chunks of all places in use for every candidate
/// place, about 10 ms of the conductor per new checkpoint with 1600 places).
pub(crate) struct ChunkUse {
    /// Each device part's places, and which of its chunks hold one of the
    /// places.
    tables: Vec<(Arc<PlaceChunks>, Vec<bool>)>,
    held: u64,
}

impl ChunkUse {
    /// The bytes the chunks of the places take on every device part.
    pub(crate) fn held(&self) -> u64 {
        self.held
    }

    /// The bytes place `place` would add: its chunk on every device part
    /// where none of the places lies in it yet.
    pub(crate) fn adds(&self, place: u32) -> u64 {
        (self.tables.iter())
            .filter(|(table, _)| place < table.capacity)
            .map(|(table, used)| match table.chunk_of(place) {
                index if used[index] => 0,
                index => table.chunk_bytes(index),
            })
            .sum()
    }

    /// The bytes the devices would lock when place `place` is used next: its
    /// chunk on every device part where it is not locked now
    /// ([`PinnedRam::place_lock`]).
    pub(crate) fn place_lock(&self, place: u32) -> u64 {
        (self.tables.iter())
            .filter(|(table, _)| place < table.capacity)
            .map(|(table, _)| {
                let index = table.chunk_of(place);
                let chunks = table.chunks.lock().unwrap_or_else(|e| e.into_inner());
                match chunks.get(index) {
                    Some(Some(_)) => 0,
                    _ => table.chunk_bytes(index),
                }
            })
            .sum()
    }

    /// Counts place `place` among the places.
    pub(crate) fn add(&mut self, place: u32) {
        for (table, used) in &mut self.tables {
            if place < table.capacity {
                let index = table.chunk_of(place);
                if !used[index] {
                    used[index] = true;
                    self.held += table.chunk_bytes(index);
                }
            }
        }
    }
}

/// The places of one device part's checkpoints on the host. See
/// [`PinnedRam::place_chunks`]. The first chunk holds the places of the
/// prompt cache's floor alone ([`crate::floor_places`], the first ones): the places
/// it keeps whatever the machine has are then as large as their lock, however
/// small a place is next to a chunk (review 1 of #198: with place 0 alone, the
/// second place of the floor locked a chunk of `per_chunk`). The other chunks
/// hold `per_chunk` places each.
#[derive(Debug)]
pub struct PlaceChunks {
    ram: PinnedRam,
    /// `None` for an executor without devices.
    device: Option<HostDevice>,
    /// The bytes of one place.
    bytes: usize,
    capacity: u32,
    per_chunk: u32,
    chunks: Mutex<Vec<Option<LockedChunk>>>,
}

impl PlaceChunks {
    /// The bytes of one place.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The chunk place `place` lies in.
    fn chunk_of(&self, place: u32) -> usize {
        match (place, self.per_chunk) {
            (_, 1) => place as usize,
            (place, _) if place < self.ram.floor_places() => 0,
            (place, per_chunk) => (1 + (place - self.ram.floor_places()) / per_chunk) as usize,
        }
    }

    /// The first place of chunk `index` and how many places it holds.
    fn chunk_places(&self, index: usize) -> (u32, u32) {
        let (first, places) = match (index, self.per_chunk) {
            (_, 1) => (index as u32, 1),
            (0, _) => (0, self.ram.floor_places()),
            (index, per_chunk) => {
                (self.ram.floor_places() + (index as u32 - 1) * per_chunk, per_chunk)
            }
        };
        (first, places.min(self.capacity.saturating_sub(first)))
    }

    /// The bytes chunk `index` takes.
    fn chunk_bytes(&self, index: usize) -> u64 {
        u64::from(self.chunk_places(index).1) * self.bytes as u64
    }

    /// Where place `place` is, and whether its chunk had to be locked for
    /// this call. The memory stays where it is while the conductor has the
    /// place in use ([`PinnedRam::place_live`]). A part whose places hold no byte (one of a
    /// split by layers with nothing but attention layers: what a checkpoint keeps is
    /// elsewhere) locks nothing for them, and nothing may be read or written there.
    pub fn pointer(&self, place: u32) -> Result<(*mut u8, bool), ModelError> {
        if place >= self.capacity {
            return Err(ModelError::Invalid(format!(
                "checkpoint place {place} of {}: the conductor names a place this part does not \
                 have",
                self.capacity
            )));
        }
        if self.bytes == 0 {
            return Ok((std::ptr::NonNull::dangling().as_ptr(), false));
        }
        let index = self.chunk_of(place);
        let (first, places) = self.chunk_places(index);
        let mut chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        if chunks.len() <= index {
            chunks.resize_with(index + 1, || None);
        }
        let fresh = chunks[index].is_none();
        if fresh {
            chunks[index] = Some(
                self.ram.lock_checkpoints(self.device.as_ref(), places as usize * self.bytes)?,
            );
        }
        let chunk = chunks[index].as_mut().expect("locked above");
        let within = (place - first) as usize * self.bytes;
        // SAFETY: the place is inside its chunk, which holds the places from
        // `first` on (the first chunk one, the others `per_chunk`, the last
        // the rest).
        Ok((unsafe { chunk.as_mut_ptr().add(within) }, fresh))
    }

    /// Where place `place` is when its chunk is locked, and `None` when the
    /// chunk was never locked or was given back: the place holds nothing
    /// then. For a reader that must not take new memory for what is gone,
    /// such as the copy of a checkpoint that leaves for the drive.
    pub fn held(&self, place: u32) -> Option<*mut u8> {
        if place >= self.capacity {
            return None;
        }
        let index = self.chunk_of(place);
        let first = self.chunk_places(index).0;
        let mut chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        let chunk = chunks.get_mut(index)?.as_mut()?;
        let within = (place - first) as usize * self.bytes;
        // SAFETY: as in `pointer`.
        Some(unsafe { chunk.as_mut_ptr().add(within) })
    }

    /// Bytes of host memory locked for the places now.
    pub fn locked(&self) -> u64 {
        let chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        chunks.iter().flatten().map(|chunk| chunk.len() as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use ares_core::units::{GIB, MIB};

    use super::*;

    /// #438: the locks of one piece of the driver's memory lie one after the other in it, in the
    /// order of the spans, whatever the spans' places in the region; bad spans are named.
    #[test]
    fn a_piece_of_the_drivers_memory_holds_its_spans_one_after_the_other() {
        let region = 64 * 4096;
        let spans = [(8 * 4096, 3 * 4096), (40 * 4096, 4096), (0, 5 * 4096)];
        let (total, insides) = piece_offsets(&spans, region).unwrap();
        assert_eq!(total, 9 * 4096);
        assert_eq!(insides, [0, 3 * 4096, 4 * 4096]);
        assert!(piece_offsets(&[], region).is_err(), "a piece of no bytes");
        assert!(piece_offsets(&[(0, 0)], region).is_err(), "a span of no bytes");
        assert!(piece_offsets(&[(100, 4096)], region).is_err(), "not on a page");
        assert!(piece_offsets(&[(0, 5000)], region).is_err(), "not whole pages");
        let past = piece_offsets(&[(62 * 4096, 3 * 4096)], region).unwrap_err();
        assert!(past.contains("a region of 262144 bytes"), "{past}");
    }

    #[test]
    fn the_tier_of_experts_may_take_all_the_limit_leaves_and_the_checkpoints_give_way_to_it() {
        let ram = PinnedRam::new(100 * MIB);
        ram.require(10 * MIB).unwrap();
        assert_eq!((ram.obtainable_experts(), ram.experts()), (90 * MIB, 0));
        // A model without experts leaves all of it to the checkpoints.
        assert_eq!((ram.experts_allowance(), ram.cache_allowance()), (90 * MIB, 90 * MIB));
        // The checkpoints hold 40 MiB; the tier of experts, which ranks above
        // them, could still have all 90, once they give back what they hold.
        ram.book_checkpoints(40 * MIB).unwrap();
        assert_eq!(ram.obtainable_experts(), 90 * MIB);
        assert_eq!(ram.books().grow(User::Experts, 90 * MIB), Err(40 * MIB));
        // A tier that can use 70 MiB leaves the checkpoints 20, and one that
        // can use everything leaves them nothing.
        ram.want_experts(70 * MIB, 0);
        assert_eq!((ram.experts_allowance(), ram.cache_allowance()), (90 * MIB, 20 * MIB));
        ram.want_experts(GIB, 0);
        assert_eq!(ram.cache_allowance(), 0);
        // And the checkpoints cannot take memory back from the tier.
        ram.release_checkpoints(40 * MIB);
        ram.book_experts(90 * MIB).unwrap();
        assert!(ram.book_checkpoints(20 * MIB).is_err());
    }

    /// #568: past the cap of the devices' memory the tier alone goes on, in ordinary memory; the
    /// others have what they have where the cap is the limit.
    #[test]
    fn past_the_devices_memory_the_tier_alone_goes_on() {
        let books = |limit: u64, cap: Option<u64>| {
            let ram = PinnedRam::new(limit);
            cap.into_iter().for_each(|cap| ram.cap_visible(cap));
            ram.require(10 * MIB).unwrap();
            ram.want_cache(50 * MIB, 5 * MIB, 0);
            ram.want_experts(200 * MIB, MIB);
            ram
        };
        let (ram, cut) = (books(100 * MIB, Some(60 * MIB)), books(60 * MIB, None));
        assert_eq!(ram.experts_allowance(), 85 * MIB);
        assert_eq!(ram.experts_visible_most(), Some(45 * MIB));
        assert_eq!((cut.experts_allowance(), cut.experts_visible_most()), (45 * MIB, None));
        assert_eq!(ram.cache_allowance(), cut.cache_allowance());
        // A cap the limit stays under is none.
        assert_eq!(books(60 * MIB, Some(60 * MIB)).experts_visible_most(), None);

        // The devices' memory up to the cap, and ordinary memory up to the limit.
        ram.book_experts(45 * MIB).unwrap();
        ram.book_ordinary(40 * MIB).unwrap();
        assert_eq!((ram.experts(), ram.experts_ordinary()), (85 * MIB, 40 * MIB));
        assert_eq!((ram.used(), ram.unbooked()), (95 * MIB, 5 * MIB), "the cache's floor");
        let refused = ram.book_ordinary(6 * MIB).unwrap_err();
        assert!(refused.starts_with("the RAM limit of 100.0 MiB has no room"), "{refused}");
        assert!(refused.contains("40.0 MiB of it in ordinary RAM"), "{refused}");

        // K and V: they need the devices' memory, which the tier gives, and it goes on beside.
        ram.release_experts(5 * MIB);
        ram.unbook_experts(User::Ordinary, 10 * MIB);
        assert_eq!(ram.book_context(12 * MIB), Err(2 * MIB), "the limit has 20 MiB");
        let refused = ram.book_cache(12 * MIB, "checkpoints").unwrap_err();
        assert!(refused.starts_with("the 60.0 MiB of RAM the devices can reach"), "{refused}");
        ram.set_context_target(12 * MIB);
        assert_eq!(ram.experts_visible_most(), Some(33 * MIB));
        assert_eq!(ram.experts_allowance(), 73 * MIB);
        assert_eq!(ram.cache_allowance(), 5 * MIB);
        ram.release_experts(7 * MIB);
        ram.book_context(12 * MIB).unwrap();

        // What fits under the cap leaves the prompt cache the rest of the cap, not of the limit.
        ram.want_experts(20 * MIB, MIB);
        ram.release_experts(33 * MIB);
        ram.unbook_experts(User::Ordinary, 30 * MIB);
        assert_eq!(ram.experts(), 0);
        assert_eq!(ram.cache_allowance(), (60 - 10 - 12 - 20) * MIB);
    }

    /// What the tier cannot give of the devices' memory is its staging and what it found stuck
    /// there, however much ordinary memory lies beside: the conversations kept above the tier do
    /// not take that room.
    #[test]
    fn ordinary_memory_does_not_hide_the_tiers_floor_in_the_devices_memory() {
        for ordinary in [0, 600] {
            let ram = PinnedRam::new(900 * MIB);
            ram.cap_visible(200 * MIB);
            ram.want_cache(500 * MIB, 5 * MIB, 0);
            ram.want_experts(800 * MIB, 20 * MIB);
            ram.book_experts(50 * MIB).unwrap();
            if ordinary > 0 {
                ram.book_ordinary(ordinary * MIB).unwrap();
            }
            ram.set_kept(Kept { conversations: 1, own: 400 * MIB, ..Kept::default() });
            assert_eq!(ram.experts_visible_most(), Some(20 * MIB), "{ordinary}");
            ram.experts_floor(ram.experts());
            assert_eq!(ram.experts_visible_most(), Some(50 * MIB), "{ordinary}");
        }
    }

    /// A lack only the cap of the devices' memory leaves names the cap; where the limit lacks room
    /// too it names the limit, with a cap or without; `who_holds` names the cap below the limit.
    #[test]
    fn what_the_cap_alone_refuses_is_not_put_on_the_limit() {
        let ram = PinnedRam::new(8 * GIB);
        ram.cap_visible(2 * GIB);
        ram.book_context(3 * GIB / 2).unwrap();
        let lacks = ram.lacking(GIB);
        assert!(lacks.what.contains("cap of their host heap"), "{lacks:?}");
        assert!(lacks.advice.contains("more --ram is no help"), "{lacks:?}");
        let who = ram.who_holds();
        assert!(who.contains("8.00 GiB") && who.contains("2.00 GiB"), "{who}");

        let ram = PinnedRam::new(8 * GIB);
        ram.book_context(15 * GIB / 2).unwrap();
        let lacks = ram.lacking(GIB);
        assert_eq!(lacks.what, "the engine's RAM limit (--ram)", "{lacks:?}");
        assert!(ram.who_holds().starts_with("the limit is 8.00 GiB; "), "{}", ram.who_holds());

        // A cap below the limit, while the limit is what lacks the room too: the limit is named.
        let ram = PinnedRam::new(8 * GIB);
        ram.cap_visible(7 * GIB);
        ram.want_experts(8 * GIB, 0);
        ram.book_experts(7 * GIB).unwrap();
        ram.book_ordinary(GIB / 2).unwrap();
        let lacks = ram.lacking(GIB);
        assert_eq!(lacks.what, "the engine's RAM limit (--ram)", "{lacks:?}");
    }

    /// K and V that lack only the devices' memory ask the tier for no ordinary memory.
    #[test]
    fn what_the_cap_alone_lacks_is_not_asked_of_ordinary_memory() {
        let ram = PinnedRam::new(100 * MIB);
        assert_eq!(ram.short_of_limit(7 * MIB), 7 * MIB, "no cap");
        ram.cap_visible(60 * MIB);
        ram.want_experts(90 * MIB, MIB);
        ram.book_experts(60 * MIB).unwrap();
        ram.book_ordinary(30 * MIB).unwrap();
        // 10 MiB are free of the limit, none under the cap.
        for (bytes, lacks) in [(8, 0), (10, 0), (12, 2)] {
            let short = ram.book_context(bytes * MIB).unwrap_err();
            assert_eq!((short, ram.short_of_limit(short)), (bytes * MIB, lacks * MIB));
        }
        // 20 free under the cap, 10 of the limit.
        ram.release_experts(20 * MIB);
        ram.book_ordinary(20 * MIB).unwrap();
        let short = ram.book_context(12 * MIB).unwrap_err();
        assert_eq!((short, ram.short_of_limit(short)), (2 * MIB, 2 * MIB));
    }

    /// K and V hold the devices' memory down to the tier's staging while another program grows:
    /// the tier gives its ordinary memory back all the same. The hook does what the store and
    /// `Flow::follow_ram` do (`tests/expert_ordinary.rs` has the store's part).
    #[test]
    fn a_tier_starved_of_the_devices_memory_still_gives_the_machine_its_ordinary_memory() {
        const STAGING: u64 = 256 * MIB;
        let (sim, machine) = Sim::new(32 * GIB, 2 * GIB);
        let ram = sim.engine(&machine, 32 * GIB, GIB);
        ram.cap_visible(12 * GIB);
        ram.want_cache(2 * GIB, 128 * MIB, 0);
        ram.on_experts(|ram, allowance| {
            let reached = || ram.experts() - ram.experts_ordinary();
            let most = ram.experts_visible_most().unwrap();
            while ram.experts() > allowance || reached() > most {
                let over = ram.experts() > allowance;
                if reached() > STAGING && (reached() > most || ram.experts_ordinary() == 0) {
                    ram.release_experts(PIECE);
                } else if over && ram.experts_ordinary() > 0 {
                    ram.unbook_experts(User::Ordinary, PIECE);
                } else {
                    // `ExpertStore::ram_floor`.
                    if over {
                        ram.experts_floor(ram.experts());
                    }
                    break;
                }
            }
            while ram.experts() + PIECE <= allowance.min(20 * GIB) {
                let there = reached() + PIECE <= most && ram.book_experts(PIECE).is_ok();
                if !there && ram.book_ordinary(PIECE).is_err() {
                    break;
                }
            }
        });
        ram.want_experts(20 * GIB, STAGING);
        ram.set_context_target(11 * GIB);
        sim.run(&machine, 20_000);
        assert!(ram.experts_visible_most().unwrap() < STAGING, "both bounds, later");
        let before = ram.experts();
        assert!(ram.experts_ordinary() > 15 * GIB, "{}", ram.experts_ordinary());
        for _ in 0..60 {
            sim.others.fetch_add(18 * GIB / 60, Ordering::SeqCst);
            sim.run(&machine, 50);
        }
        sim.run(&machine, 20_000);
        assert!(ram.experts() + 6 * GIB < before, "{} of {before}", ram.experts());
        assert!(sim.available() >= machine.headroom(), "{}", sim.available());
    }

    /// An engine that follows the machine asks for the tier's part past the cap too, and for no
    /// more of the prompt cache than the cap leaves it.
    #[test]
    fn the_machine_is_asked_for_the_tier_past_the_cap() {
        let sim = |cap: Option<u64>, limit: u64| {
            let ram = PinnedRam::new(limit);
            cap.into_iter().for_each(|cap| ram.cap_visible(cap));
            ram.want_cache(500 * MIB, 5 * MIB, 0);
            ram.want_experts(80 * MIB, MIB);
            ram.shared.wants()
        };
        let (past, cut) = (sim(Some(60 * MIB), 100 * MIB), sim(None, 60 * MIB));
        assert_eq!((past.experts_want.most, cut.experts_want.most), (79 * MIB, 54 * MIB));
        assert_eq!((past.cache_want.most, cut.cache_want.most), (0, 0));
        let room = sim(Some(90 * MIB), 100 * MIB);
        assert_eq!((room.experts_want.most, room.cache_want.most), (79 * MIB, 5 * MIB));
    }

    #[test]
    fn checkpoints_without_room_are_a_lack_of_memory_and_not_an_invalid_request() {
        let ram = PinnedRam::new(100 * MIB);
        ram.book_checkpoints(80 * MIB).unwrap();
        let error = ram.book_checkpoints(40 * MIB).unwrap_err();
        assert!(error.is_no_room(), "{error:?}");
        assert!(error.to_string().contains("has no room for"), "{error}");
    }

    #[test]
    fn a_measurement_books_its_memory_for_a_moment_under_the_limit() {
        let ram = PinnedRam::new(100 * MIB);
        ram.require(10 * MIB).unwrap();
        let moment = ram.book_for_a_moment(64 * MIB, "the probe").unwrap();
        assert_eq!(ram.used(), 74 * MIB);
        // The limit holds for it as for everything page-locked (review of #219).
        let refused = ram.book_for_a_moment(64 * MIB, "the probe").unwrap_err();
        assert!(refused.contains("the probe"), "{refused}");
        drop(moment);
        assert_eq!(ram.used(), 10 * MIB);
    }

    /// The tier of experts gives the prompt cache the room of the conversations that spare more
    /// than its slots, and no more: what they do not hold stays the tier's. It keeps the slots
    /// that spare more than they do, and its floor.
    #[test]
    fn the_tier_gives_the_room_of_the_conversations_that_spare_more_and_no_more() {
        let ram = PinnedRam::new(1000 * MIB);
        ram.want_cache(800 * MIB, 10 * MIB, 0);
        ram.want_experts(900 * MIB, 100 * MIB);
        let allowed = || (ram.experts_allowance() / MIB, ram.cache_allowance() / MIB);
        assert_eq!(allowed(), (990, 100), "all but the floor, and what the tier does not want");
        let kept = |own: u64, before: u64| Kept {
            conversations: 1,
            own: own * MIB,
            before: before * MIB,
            ..Kept::default()
        };
        ram.set_kept(kept(300, 400));
        assert_eq!(allowed(), (690, 310));
        // What the tier still holds of it is not there yet.
        ram.book_experts(900 * MIB).unwrap();
        assert_eq!(allowed(), (690, 100));
        ram.release_experts(900 * MIB);
        ram.set_kept(kept(950, 400));
        assert_eq!(allowed(), (400, 600));
        ram.set_kept(kept(950, 0));
        assert_eq!(allowed(), (100, 900), "the tier's floor");
        ram.set_kept(Kept::default());
        assert_eq!(allowed(), (990, 100));
    }

    #[test]
    fn places_without_a_device_are_booked_a_chunk_at_a_time_and_kept_until_the_sweep() {
        let ram = PinnedRam::new(100 * MIB);
        // Places of 1 MiB, four to a chunk after the first, which holds the
        // two places of the prompt cache's floor alone, as the host executor
        // has them.
        let places = ram.place_chunks(None, MIB, 9, 4 * MIB as usize);
        assert_eq!(ram.places_lock(&[0, 1]), 2 * MIB, "the floor locks its two places");
        assert_eq!(ram.places_lock(&[0, 1, 2]), 6 * MIB);
        assert!(places.pointer(0).unwrap().1, "the first copy locks the chunk");
        assert!(!places.pointer(1).unwrap().1, "the floor's second place shares the first chunk");
        assert!(places.pointer(2).unwrap().1);
        assert!(!places.pointer(3).unwrap().1, "a place of a locked chunk takes nothing");
        assert_eq!((ram.checkpoints(), places.locked()), (6 * MIB, 6 * MIB));
        // Places 3 and 5 lie in a chunk that is there, 6 in the last, of the three places left.
        assert_eq!(ram.places_lock(&[3, 5, 6]), 3 * MIB);
        assert!(places.held(6).is_none());

        // A place the conductor calls unused keeps its chunk while the prompt
        // cache is within its allowance; the sweep gives back only chunks
        // in which no place is in use.
        ram.place_live(0, false);
        ram.place_live(2, true);
        assert_eq!(ram.sweep_checkpoints(), 0);
        ram.want_experts(GIB, 0);
        assert_eq!(ram.sweep_checkpoints(), 2 * MIB);
        assert_eq!((ram.checkpoints(), places.locked()), (4 * MIB, 4 * MIB));
        assert!(places.held(0).is_none() && places.held(2).is_some());
        // Its next copy books the chunk again, where the limit has room.
        assert!(places.pointer(0).unwrap().1);
        assert_eq!(ram.checkpoints(), 6 * MIB);
    }

    /// A device part without any state a checkpoint keeps: the places of the others lock as they
    /// come into use, and none of its own is an allocation of nothing, which the drivers refuse.
    #[test]
    fn a_part_whose_places_hold_nothing_locks_nothing() {
        let ram = PinnedRam::new(100 * MIB);
        let state = ram.place_chunks(None, MIB, 9, 4 * MIB as usize);
        let none = ram.place_chunks(None, 0, 9, 4 * MIB as usize);
        ram.hold_places(&[0, 5]).unwrap();
        assert_eq!((ram.checkpoints(), state.locked(), none.locked()), (6 * MIB, 6 * MIB, 0));
        assert!(state.held(5).is_some() && none.held(5).is_none(), "nothing is locked for it");
        assert!(!none.pointer(5).unwrap().1);
        assert!(none.pointer(9).is_err(), "a place past the capacity is still a mistake");
        assert_eq!(ram.places_lock(&[1, 4, 6]), 3 * MIB, "the chunk of place 6 alone");
    }

    /// #305: a place whose chunk the limit has no room for is a lack of room that the part
    /// (`Places::pointer`) turns into the refusal of that slot's request, not an invalid call; the
    /// places that fit are not touched, and the refused one locks once room is there.
    #[test]
    fn a_place_the_limit_has_no_room_for_is_refused_as_a_lack_of_room() {
        let ram = PinnedRam::new(10 * MIB);
        // A place a chunk, 4 MiB each: two fit, the third does not.
        let places = ram.place_chunks(None, 4 * MIB, 4, 4 * MIB as usize);
        assert!(places.pointer(0).is_ok());
        assert!(places.pointer(1).is_ok());
        let error = places.pointer(2).unwrap_err();
        assert!(error.is_no_room(), "{error:?}");
        assert!(places.pointer(1).is_ok(), "a place that is locked stays usable");
        assert_eq!(ram.checkpoints(), 8 * MIB);
        // A place that does not exist is the conductor's mistake, not a lack of room.
        assert!(!places.pointer(9).unwrap_err().is_no_room());
    }

    #[test]
    fn a_place_in_use_whose_chunk_is_not_locked_yet_counts_in_the_sweep() {
        let ram = PinnedRam::new(100 * MIB);
        // A place a chunk; the prompt cache may hold its floor of one place.
        let places = ram.place_chunks(None, MIB, 4, MIB as usize);
        ram.want_cache(4 * MIB, MIB, 0);
        ram.want_experts(GIB, 0);
        assert_eq!(ram.cache_allowance(), MIB);
        // Place 1 held a checkpoint that went; place 2 was taken for a save
        // that waits for its record, and locks its chunk when that runs.
        assert!(places.pointer(1).unwrap().1);
        ram.place_live(1, false);
        ram.place_live(2, true);
        // The books hold one place, within the allowance, and will hold two:
        // the chunk nobody uses goes (#101).
        assert_eq!(ram.sweep_checkpoints(), MIB);
        assert!(places.held(1).is_none());
        assert!(places.pointer(2).unwrap().1);
        assert_eq!(ram.checkpoints(), MIB);
        assert_eq!(ram.sweep_checkpoints(), 0, "the place in use keeps its chunk");
    }

    #[test]
    fn the_context_beyond_vram_takes_its_room_from_the_tier_of_experts() {
        let ram = PinnedRam::new(100 * MIB);
        ram.require(10 * MIB).unwrap();
        ram.want_experts(GIB, 0);
        ram.book_experts(90 * MIB).unwrap();
        assert_eq!(ram.experts_allowance(), 90 * MIB);
        // A step will hold 30 MiB of K and V beyond VRAM: the tier's allowance
        // leaves them from now on.
        ram.set_context_target(30 * MIB);
        assert_eq!(ram.experts_allowance(), 60 * MIB);
        // Until the tier gives them up the booking finds no room, and says how
        // much others would have to give.
        assert_eq!(ram.book_context(30 * MIB), Err(30 * MIB));
        ram.release_experts(30 * MIB);
        ram.book_context(30 * MIB).unwrap();
        assert_eq!(ram.context(), 30 * MIB);
        // Neither the prompt cache nor the tier takes it back.
        assert!(ram.book_checkpoints(MIB).is_err());
        assert!(ram.book_experts(MIB).is_err());
        // Given back, the room is the tier's again.
        ram.release_context(30 * MIB);
        ram.set_context_target(0);
        assert_eq!((ram.context(), ram.experts_allowance()), (0, 90 * MIB));
    }

    /// The claim on the machine counts the tier above the books' floor and its worth from the
    /// first RAM slot past VRAM: where the tier found nothing more to give, that floor holds
    /// its hottest slots beside the staging, and the worth in the claim starts past them (review
    /// of #211: the pool valued the model's next byte at a hotter step than the one it holds).
    #[test]
    fn the_worth_in_the_tiers_claim_starts_past_the_slots_its_floor_holds() {
        use crate::expert_store::{ExpertPool, Place};
        let ram = PinnedRam::new(100 * MIB);
        let pool = ExpertPool::new();
        let seat = pool.join("a", Vec::new());
        ram.join_pool(seat.clone());
        ram.want_experts(80 * MIB, 4 * MIB);
        seat.set_worth(vec![(Place::Ram, vec![(10 * MIB, 3.0), (60 * MIB, 1.0)].into())]);
        let worth = || ram.shared.wants().claim.worth.unwrap();
        assert_eq!(&*worth(), &[(10 * MIB, 3.0), (60 * MIB, 1.0)], "the staging is no slot");
        // Nothing more to give at 20 MiB: 16 MiB of slots beside the 4 of staging.
        ram.experts_floor(20 * MIB);
        assert_eq!(&*worth(), &[(54 * MIB, 1.0)]);
    }

    #[test]
    fn the_pool_line_names_who_holds_the_limit_when_the_machine_has_the_tier_at_its_floor() {
        use crate::expert_store::ExpertPool;
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let pool = ExpertPool::new();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = lines.clone();
        pool.on_log(Arc::new(move |line| sink.lock().unwrap().push(line)));
        let seat = pool.join("a", Vec::new());
        let ram = sim.engine(&machine, 64 * GIB, GIB);
        ram.join_pool(seat.clone());
        seat.set_floors(vec![(Place::Ram, 8 * GIB)]);
        ram.want_experts(8 * GIB, 0);
        let lines = lines.lock().unwrap();
        let line = lines.iter().find(|line| line.contains("a holds RAM")).expect("the pool line");
        assert!(
            line.contains("its hot set 8.00 GiB; the limit is 64.00 GiB"),
            "the line names who holds the RAM limit: {line}"
        );
        assert!(line.contains("the tier of experts"), "{line}");
    }

    #[test]
    fn far_k_and_v_of_finished_requests_counts_as_prompt_cache_and_not_against_the_tier() {
        let ram = PinnedRam::new(100 * MIB);
        ram.require(10 * MIB).unwrap();
        ram.want_experts(GIB, 0);
        // The far pools hold 30 MiB of K and V: 10 for running sequences, 20
        // for pages only the prompt cache holds.
        ram.book_context(30 * MIB).unwrap();
        ram.set_context_cached(20 * MIB);
        // The tier may have all but the running sequences' 10: the cached 20
        // are the prompt cache's, which ranks below it.
        assert_eq!(ram.experts_allowance(), 80 * MIB);
        assert_eq!(ram.cache_allowance(), 0, "the tier wants everything");
        let wants = ram.shared.wants();
        assert_eq!(wants.cache_held, 20 * MIB, "the machine sees them as the cache's");
        // When the cache gives them up (the conductor takes the pages off
        // the devices) and the pieces are unlocked, the tier gets the memory.
        ram.set_context_cached(0);
        ram.release_context(20 * MIB);
        assert_eq!(ram.experts_allowance(), 80 * MIB);
        ram.book_experts(80 * MIB).unwrap();
        assert_eq!(ram.unbooked(), 0);
    }

    #[test]
    fn the_executors_memory_and_the_checkpoints_share_one_limit() {
        let ram = PinnedRam::new(10 * MIB);
        ram.require(4 * MIB).unwrap();
        assert_eq!((ram.used(), ram.checkpoints(), ram.limit()), (4 * MIB, 0, 10 * MIB));
        // What the required users hold is not left to the checkpoints.
        let error = ram.require(7 * MIB).unwrap_err().to_string();
        assert!(error.contains("the buffers the engine needs to run"), "{error}");
        assert_eq!(ram.used(), 4 * MIB, "a refusal books nothing");
    }

    const PIECE: u64 = 64 * MIB;

    /// A machine of `total` bytes on which other programs hold `others`:
    /// what is available is what neither they nor the engines hold.
    struct Sim {
        total: u64,
        others: AtomicU64,
        engines: Mutex<Vec<PinnedRam>>,
        ms: AtomicU64,
    }

    impl Sim {
        fn new(total: u64, others: u64) -> (Arc<Self>, Arc<Machine>) {
            let sim = Arc::new(Self {
                total,
                others: AtomicU64::new(others),
                engines: Mutex::new(Vec::new()),
                ms: AtomicU64::new(0),
            });
            let rule = Rule {
                reserve: 128 * MIB,
                speed: GIB,
                latency: Duration::from_millis(50),
                piece: PIECE,
                ..Rule::default()
            };
            let (memory, clock) = (sim.clone(), sim.clone());
            let machine = Machine::new(
                rule,
                move || Some(memory.available()),
                move || Duration::from_millis(clock.ms.load(Ordering::SeqCst)),
            );
            (sim, machine)
        }

        fn available(&self) -> u64 {
            let engines: u64 = self.engines.lock().unwrap().iter().map(PinnedRam::used).sum();
            self.total.saturating_sub(self.others.load(Ordering::SeqCst) + engines)
        }

        /// An engine that follows `machine` below `limit` and needs
        /// `required` bytes to run.
        fn engine(&self, machine: &Arc<Machine>, limit: u64, required: u64) -> PinnedRam {
            let ram = PinnedRam::following(limit, machine);
            ram.require(required).unwrap();
            self.engines.lock().unwrap().push(ram.clone());
            ram
        }

        /// Looks at the machine every 50 ms for `ms` milliseconds.
        fn run(&self, machine: &Machine, ms: u64) {
            for _ in 0..ms / 50 {
                self.ms.fetch_add(50, Ordering::SeqCst);
                machine.look().expect("the machine says what it has");
            }
        }
    }

    /// A tier of experts that can use `want` bytes and follows its
    /// allowance in pieces, as the store does.
    fn tier(ram: &PinnedRam, want: u64) {
        ram.on_experts(move |ram, allowance| {
            while ram.experts() > allowance {
                ram.release_experts(PIECE.min(ram.experts()));
            }
            while ram.experts() + PIECE <= allowance.min(want) {
                ram.book_experts(PIECE).unwrap();
            }
        });
        ram.want_experts(want, 0);
    }

    /// A prompt cache with a budget of `want` bytes that keeps as many
    /// checkpoints of 64 MiB as it is allowed.
    fn cache(ram: &PinnedRam, want: u64) {
        ram.on_cache(|ram| {
            let allowance = ram.cache_allowance();
            while ram.checkpoints() > allowance {
                ram.release_checkpoints(PIECE.min(ram.checkpoints()));
            }
        });
        ram.want_cache(want, 0, 0);
    }

    /// The cache takes checkpoints as far as it may.
    fn fill(ram: &PinnedRam) {
        while ram.checkpoints() + PIECE <= ram.cache_allowance() {
            ram.book_checkpoints(PIECE).unwrap();
        }
    }

    fn required(ram: &PinnedRam) -> u64 {
        ram.used() - ram.experts() - ram.checkpoints()
    }

    /// Lets the caches fill and the tiers follow until nothing moves any more.
    fn settle(sim: &Sim, machine: &Machine, engines: &[&PinnedRam]) {
        for _ in 0..600 {
            engines.iter().for_each(|ram| fill(ram));
            sim.run(machine, 50);
        }
    }

    /// The order holds where the machine's free memory is less than the limit: the tier keeps the
    /// slots that spare more than the conversations kept above the rest, these fill what is left.
    #[test]
    fn conversations_that_spare_more_fill_where_the_machine_has_less_than_the_limit() {
        for limit in [20 * GIB, 64 * GIB] {
            let (sim, machine) = Sim::new(32 * GIB, 16 * GIB);
            let ram = sim.engine(&machine, limit, GIB);
            tier(&ram, 40 * GIB);
            cache(&ram, 30 * GIB);
            assert!(ram.experts() > 14 * GIB, "all of it before the weighing");
            ram.set_kept(Kept { own: 30 * GIB, before: 4 * GIB, ..Kept::default() });
            settle(&sim, &machine, &[&ram]);
            assert!(ram.experts().abs_diff(4 * GIB) <= 2 * PIECE, "{}", ram.experts());
            assert!(ram.checkpoints() > 10 * GIB, "{}", ram.checkpoints());
            assert!(sim.available() >= machine.headroom());
        }
    }

    /// When another program grows, the slots that spare less than the conversations kept above them
    /// go first, then those; the tier never grows at their cost.
    #[test]
    fn another_program_takes_the_slots_worth_less_and_then_the_prompt_cache() {
        let (sim, machine) = Sim::new(32 * GIB, 12 * GIB);
        let ram = sim.engine(&machine, 20 * GIB, GIB);
        tier(&ram, 40 * GIB);
        cache(&ram, 8 * GIB);
        ram.set_kept(Kept { own: 8 * GIB, before: 4 * GIB, ..Kept::default() });
        settle(&sim, &machine, &[&ram]);
        assert_eq!(ram.checkpoints(), 8 * GIB);
        // Slots that went to the cache are no slow release: the headroom stays small.
        sim.others.fetch_add(GIB, Ordering::SeqCst);
        sim.run(&machine, 500);
        assert!(machine.seen().1 <= Duration::from_millis(100), "{:?}", machine.seen());
        sim.others.fetch_sub(GIB, Ordering::SeqCst);
        settle(&sim, &machine, &[&ram]);
        let before = ram.experts();
        assert!(before > 10 * GIB, "what the cache cannot use is the tier's: {before}");
        // 4 GiB over a second: a jump would raise the headroom.
        let others_grow = || {
            for _ in 0..20 {
                sim.others.fetch_add(4 * GIB / 20, Ordering::SeqCst);
                sim.run(&machine, 50);
            }
        };
        others_grow();
        settle(&sim, &machine, &[&ram]);
        assert_eq!(ram.checkpoints(), 8 * GIB, "worth more than the slots that went");
        assert!((6 * GIB..before - 3 * GIB).contains(&ram.experts()), "{}", ram.experts());
        others_grow();
        settle(&sim, &machine, &[&ram]);
        assert!(ram.experts().abs_diff(4 * GIB) <= 2 * PIECE, "{}", ram.experts());
        assert!((6 * GIB..7 * GIB).contains(&ram.checkpoints()), "{}", ram.checkpoints());
    }

    /// The same under the cap that several engines share, with the machine's memory to spare.
    #[test]
    fn conversations_that_spare_more_fill_under_a_shared_cap() {
        let (sim, machine) = Sim::new(64 * GIB, 0);
        let engines = [(); 2].map(|()| {
            let ram = sim.engine(&machine, 64 * GIB, GIB);
            ram.share_the_cap();
            ram
        });
        machine.set_cap(Some(16 * GIB));
        for ram in &engines {
            tier(ram, 40 * GIB);
            cache(ram, 30 * GIB);
        }
        sim.run(&machine, 1000);
        for ram in &engines {
            ram.set_kept(Kept { own: 30 * GIB, before: 4 * GIB, ..Kept::default() });
        }
        settle(&sim, &machine, &[&engines[0], &engines[1]]);
        for ram in &engines {
            assert!(ram.experts().abs_diff(4 * GIB) <= 2 * PIECE, "{}", ram.experts());
            assert!(ram.checkpoints().abs_diff(3 * GIB) <= 2 * PIECE, "{}", ram.checkpoints());
        }
        assert!(engines.iter().map(PinnedRam::used).sum::<u64>() <= 16 * GIB);
    }

    /// Where the machine has less than the limit, a sequence that ends leaves its K and V to the
    /// prompt cache: the tier of experts gives nothing for those that are kept, and takes nothing for
    /// those that go, before they are gone.
    #[test]
    fn k_and_v_that_a_sequence_leaves_to_the_cache_move_no_expert() {
        for kept in [2 * GIB, 0] {
            let (sim, machine) = Sim::new(32 * GIB, 16 * GIB);
            let ram = sim.engine(&machine, 64 * GIB, GIB);
            tier(&ram, 40 * GIB);
            ram.want_cache(GIB, 0, 0);
            ram.set_context_target(2 * GIB);
            sim.others.fetch_add(2 * GIB, Ordering::SeqCst);
            sim.run(&machine, 200);
            sim.others.fetch_sub(2 * GIB, Ordering::SeqCst);
            ram.book_context(2 * GIB).unwrap();
            sim.run(&machine, 1000);
            let experts = ram.experts();
            assert!(experts > 8 * GIB, "{experts}");
            ram.set_kept(Kept { conversations: 1, far: kept, ..Kept::default() });
            ram.set_context_cached(2 * GIB);
            sim.run(&machine, 1000);
            assert_eq!(ram.experts(), experts, "{kept} kept");
            assert!(!ram.kept_is_short());
        }
    }

    /// The K and V beyond VRAM that a model's conversations hold are its prompt cache's, kept above
    /// its experts or not: another model that needs the room gets it, though the first one is idle.
    /// They counted like those of running requests, and nothing took them.
    #[test]
    fn the_conversations_of_an_idle_engine_give_way_to_the_experts_of_another() {
        let (sim, machine) = Sim::new(64 * GIB, 0);
        let engines = [(); 2].map(|()| {
            let ram = sim.engine(&machine, 64 * GIB, GIB);
            ram.share_the_cap();
            ram
        });
        machine.set_cap(Some(16 * GIB));
        let [idle, other] = &engines;
        tier(idle, 8 * GIB);
        idle.want_cache(GIB, 0, 0);
        idle.on_cache(|ram| {
            while ram.context_cached() > ram.cache_allowance() {
                ram.release_context(PIECE);
                ram.set_context_cached(ram.context_cached() - PIECE);
            }
        });
        sim.run(&machine, 1000);
        idle.book_context(4 * GIB).unwrap();
        idle.set_context_cached(4 * GIB);
        idle.set_kept(Kept { conversations: 4, far: 4 * GIB, before: 2 * GIB, ..Kept::default() });
        sim.run(&machine, 1000);
        assert_eq!((idle.context_kept(), idle.experts()), (4 * GIB, 8 * GIB), "room for both");
        assert!(!idle.kept_is_short());
        tier(other, 40 * GIB);
        sim.run(&machine, 5000);
        assert_eq!((idle.context_cached(), idle.context_kept()), (0, 0));
        assert_eq!((idle.experts(), other.experts()), (7 * GIB, 7 * GIB));
        assert!(engines.iter().map(PinnedRam::used).sum::<u64>() <= 16 * GIB);
    }

    #[test]
    fn a_tier_takes_what_the_machine_has_less_the_headroom_and_never_more_than_the_limit() {
        // 32 GiB, 10 of them taken by others; the engine needs 1 GiB to run.
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let ram = sim.engine(&machine, 64 * GIB, GIB);
        tier(&ram, 40 * GIB);
        // What is free is taken at once, at the load.
        let headroom = machine.headroom();
        assert!(ram.experts() > 20 * GIB, "{}", ram.experts());
        assert!(sim.available() >= headroom, "{} {headroom}", sim.available());
        assert!(sim.available() < headroom + 4 * PIECE, "{} {headroom}", sim.available());
        // And it stays there while nothing changes.
        let held = ram.experts();
        sim.run(&machine, 10_000);
        assert_eq!(ram.experts(), held);

        // The same machine and a limit of 8 GiB: the limit holds.
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let ram = sim.engine(&machine, 8 * GIB, GIB);
        tier(&ram, 40 * GIB);
        sim.run(&machine, 10_000);
        assert_eq!((ram.experts(), ram.used()), (7 * GIB, 8 * GIB));
    }

    #[test]
    fn memory_goes_back_when_another_program_grows_and_is_taken_again_after_a_wait() {
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let ram = sim.engine(&machine, 64 * GIB, GIB);
        tier(&ram, 40 * GIB);
        let before = ram.experts();
        // Another program grows by 3 GiB over a second.
        for _ in 0..20 {
            sim.others.fetch_add(3 * GIB / 20, Ordering::SeqCst);
            sim.run(&machine, 50);
        }
        sim.run(&machine, 500);
        let headroom = machine.headroom();
        assert!(sim.available() >= headroom, "{} {headroom}", sim.available());
        let given = before - ram.experts();
        assert!((3 * GIB..3 * GIB + GIB / 2).contains(&given), "{given}");
        assert_eq!(required(&ram), GIB, "what the engine needs to run is never given");

        // The program ends. Nothing is taken for three seconds, then all of it.
        sim.others.fetch_sub(3 * GIB, Ordering::SeqCst);
        let low = ram.experts();
        sim.run(&machine, 2_900);
        assert_eq!(ram.experts(), low, "the memory has not been free for long enough");
        sim.run(&machine, 300);
        assert!(ram.experts() >= low + 3 * GIB - 4 * PIECE, "{} {low}", ram.experts());
        assert!(sim.available() >= machine.headroom());

        // It allocates again ten seconds later: the engine took too early,
        // so the next time it waits twice as long.
        sim.run(&machine, 10_000);
        sim.others.fetch_add(GIB, Ordering::SeqCst);
        sim.run(&machine, 1_000);
        assert_eq!(machine.seen().2, Duration::from_secs(6));
        sim.others.fetch_sub(GIB, Ordering::SeqCst);
        let low = ram.experts();
        sim.run(&machine, 5_900);
        assert_eq!(ram.experts(), low);
        sim.run(&machine, 300);
        assert!(ram.experts() > low);
    }

    #[test]
    fn the_checkpoints_give_way_first_and_the_tier_only_when_they_have_nothing_left() {
        let (sim, machine) = Sim::new(32 * GIB, 16 * GIB);
        let ram = sim.engine(&machine, 64 * GIB, GIB);
        // The tier can use 8 GiB and gets them; the cache has the rest.
        tier(&ram, 8 * GIB);
        cache(&ram, 32 * GIB);
        fill(&ram);
        sim.run(&machine, 5_000);
        fill(&ram);
        let cached = ram.checkpoints();
        assert_eq!(ram.experts(), 8 * GIB);
        assert!(cached > 6 * GIB && sim.available() >= machine.headroom(), "{cached}");

        // 2 GiB go to another program: checkpoints go, no expert does.
        for _ in 0..40 {
            sim.others.fetch_add(2 * GIB / 40, Ordering::SeqCst);
            sim.run(&machine, 50);
        }
        sim.run(&machine, 500);
        assert_eq!(ram.experts(), 8 * GIB);
        let given = cached - ram.checkpoints();
        assert!((2 * GIB - 4 * PIECE..3 * GIB).contains(&given), "{given}");
        assert!(sim.available() >= machine.headroom());

        // 8 GiB more: the cache is empty before the tier gives anything.
        for _ in 0..160 {
            sim.others.fetch_add(8 * GIB / 160, Ordering::SeqCst);
            sim.run(&machine, 50);
        }
        sim.run(&machine, 500);
        assert_eq!(ram.checkpoints(), 0);
        assert_eq!(ram.cache_allowance(), 0, "and it may take no new checkpoint");
        assert!(ram.experts() < 6 * GIB && ram.experts() > 3 * GIB, "{}", ram.experts());
        assert!(sim.available() >= machine.headroom());
        assert_eq!(required(&ram), GIB);

        // When memory is free again the tier is filled first.
        sim.others.fetch_sub(4 * GIB, Ordering::SeqCst);
        sim.run(&machine, 400_000);
        assert_eq!(ram.experts(), 8 * GIB);
        fill(&ram);
        assert!(ram.checkpoints() > 0);
    }

    #[test]
    fn the_floor_of_the_checkpoints_is_theirs_whatever_the_machine_and_the_tier_take() {
        // A fixed limit: the tier of experts may take all the limit leaves
        // but the one place the cache cannot work without.
        let ram = PinnedRam::new(100 * MIB);
        ram.require(10 * MIB).unwrap();
        ram.want_cache(40 * MIB, 8 * MIB, 0);
        ram.want_experts(GIB, 0);
        assert_eq!((ram.experts_allowance(), ram.cache_allowance()), (82 * MIB, 8 * MIB));
        // A floor is never more than what the cache can use at all.
        ram.want_cache(4 * MIB, 8 * MIB, 0);
        assert_eq!(ram.cache_allowance(), 4 * MIB);

        // A machine to follow, on which other programs leave nothing: the
        // checkpoints go down to their floor and no further, and the machine
        // asks for nothing it cannot have: no release is owed.
        let (sim, machine) = Sim::new(32 * GIB, 16 * GIB);
        let ram = sim.engine(&machine, 64 * GIB, GIB);
        tier(&ram, 8 * GIB);
        cache(&ram, 32 * GIB);
        ram.want_cache(32 * GIB, PIECE, 0);
        fill(&ram);
        sim.run(&machine, 5_000);
        fill(&ram);
        assert!(ram.checkpoints() > 6 * GIB);
        for _ in 0..200 {
            sim.others.fetch_add(10 * GIB / 200, Ordering::SeqCst);
            sim.run(&machine, 50);
        }
        sim.run(&machine, 500);
        assert_eq!((ram.cache_allowance(), ram.checkpoints()), (PIECE, PIECE));
        assert!(ram.experts() < 6 * GIB && ram.experts() > 3 * GIB, "{}", ram.experts());
        let look = machine.look().unwrap();
        assert_eq!(look.owed, 0, "the floor is not memory the machine waits for: {look:?}");
        assert_eq!(required(&ram), GIB);
        // When memory is free again the tier is filled first, as without a
        // floor, and the checkpoints take what is left.
        sim.others.fetch_sub(4 * GIB, Ordering::SeqCst);
        sim.run(&machine, 400_000);
        assert_eq!(ram.experts(), 8 * GIB);
        fill(&ram);
        assert!(ram.checkpoints() > PIECE);
    }

    #[test]
    fn two_models_in_one_pool_divide_the_tiers_by_their_hot_sets_and_their_steps() {
        use crate::expert_store::{ExpertPool, Place};
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let pool = ExpertPool::new();
        let (a, b) = (pool.join("a", Vec::new()), pool.join("b", Vec::new()));
        let first = sim.engine(&machine, 64 * GIB, GIB);
        let second = sim.engine(&machine, 64 * GIB, 128 * MIB);
        first.join_pool(a.clone());
        second.join_pool(b.clone());
        // b's hot set is 3 GiB of RAM; a's 1 GiB.
        a.set_floors(vec![(Place::Ram, GIB)]);
        b.set_floors(vec![(Place::Ram, 3 * GIB)]);
        tier(&first, 40 * GIB);
        tier(&second, 40 * GIB);
        sim.run(&machine, 2_000);
        // Neither has run a step: the hot sets, and even shares of the rest.
        let (even_a, even_b) = (first.experts(), second.experts());
        assert!((even_a + 2 * GIB).abs_diff(even_b) <= 2 * PIECE, "{even_a} {even_b}");
        let both = even_a + even_b;
        // a serves alone for long: it takes all but b's hot set, which b keeps.
        for _ in 0..4096 {
            a.stepped();
        }
        sim.run(&machine, 2_000);
        let (busy, idle) = (first.experts(), second.experts());
        assert!((3 * GIB..=3 * GIB + 2 * PIECE).contains(&idle), "{busy} {idle}");
        assert!(busy + idle + 4 * PIECE >= both, "{busy} {idle} {both}");
        // b is asked again: the loan comes back as its steps come in.
        for _ in 0..4096 {
            b.stepped();
        }
        sim.run(&machine, 2_000);
        assert!(second.experts() > first.experts(), "{} {}", first.experts(), second.experts());
        assert!(first.experts() >= GIB, "a keeps its hot set: {}", first.experts());
    }

    #[test]
    fn two_engines_share_what_the_machine_has() {
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        let first = sim.engine(&machine, 64 * GIB, GIB);
        tier(&first, 40 * GIB);
        let alone = first.experts();
        assert!(alone > 20 * GIB);
        // A second model is loaded: what it needs to run comes out of the
        // first one's tier, and the tiers end with the same.
        let second = sim.engine(&machine, 64 * GIB, 128 * MIB);
        tier(&second, 40 * GIB);
        sim.run(&machine, 2_000);
        let (a, b) = (first.experts(), second.experts());
        assert!(a.abs_diff(b) <= 2 * PIECE, "{a} {b}");
        assert!(a + b <= alone && a + b + 8 * PIECE >= alone, "{a} {b} {alone}");
        assert!(sim.available() >= machine.headroom());
        // The second is unloaded: its memory is the first one's to take.
        sim.engines.lock().unwrap().pop();
        drop(second);
        sim.run(&machine, 5_000);
        assert!(first.experts() + 4 * PIECE >= alone, "{} {alone}", first.experts());
    }

    #[test]
    fn engines_under_one_cap_book_no_more_than_it_together() {
        let (sim, machine) = Sim::new(32 * GIB, 10 * GIB);
        machine.set_cap(Some(12 * GIB));
        // Each engine's own limit is the whole cap: the two share it.
        let first = sim.engine(&machine, 12 * GIB, GIB);
        first.share_the_cap();
        tier(&first, 40 * GIB);
        let alone = first.used();
        assert!(alone <= 12 * GIB && alone + 4 * PIECE >= 12 * GIB, "{alone}");
        let second = sim.engine(&machine, 12 * GIB, 128 * MIB);
        second.share_the_cap();
        tier(&second, 40 * GIB);
        sim.run(&machine, 2_000);
        let (a, b) = (first.used(), second.used());
        assert!(a + b <= 12 * GIB, "{a} {b}");
        assert!(a + b + 8 * PIECE >= 12 * GIB, "the cap is used: {a} {b}");
        assert!(second.experts() > 4 * GIB, "{}", second.experts());
        // Without the cap the machine's memory is theirs again.
        machine.set_cap(None);
        sim.run(&machine, 5_000);
        assert!(first.used() + second.used() > 16 * GIB);
    }

    #[test]
    fn a_part_of_its_own_is_kept_from_the_engines_that_share_the_cap() {
        let (sim, machine) = Sim::new(64 * GIB, 4 * GIB);
        // A model without a part of its own, loaded first: the whole server limit is its.
        let shared = sim.engine(&machine, 24 * GIB, GIB);
        shared.share_the_cap();
        machine.set_cap(Some(24 * GIB));
        tier(&shared, 40 * GIB);
        sim.run(&machine, 2_000);
        assert!(shared.used() + 4 * PIECE >= 24 * GIB, "{}", shared.used());
        // A model with a part of 12 GiB loads beside it: the sharing model gets what the part
        // leaves, and the part is the other's whole, its tier grows into it.
        machine.set_cap(Some(12 * GIB));
        let part = sim.engine(&machine, 12 * GIB, GIB);
        tier(&part, 40 * GIB);
        sim.run(&machine, 2_000);
        assert_eq!(shared.limit(), 12 * GIB);
        assert!(shared.used() <= 12 * GIB, "{}", shared.used());
        assert!(part.used() + 4 * PIECE >= 12 * GIB, "the part is used whole: {}", part.used());
        // The part's model is unloaded: the server limit is the sharing model's again.
        sim.engines.lock().unwrap().pop();
        drop(part);
        machine.set_cap(Some(24 * GIB));
        sim.run(&machine, 5_000);
        assert_eq!(shared.limit(), 24 * GIB);
        assert!(shared.used() + 4 * PIECE >= 24 * GIB, "{}", shared.used());
    }
}
