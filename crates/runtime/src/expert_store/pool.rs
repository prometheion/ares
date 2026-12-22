//! The expert pool: the memory of the expert tiers of every mixture a process has loaded,
//! as one pool (#120).
//!
//! Each loaded mixture has its own store, with its own slots: a slot follows its model's
//! quant and the width of its experts, so the stores of two models have slot classes of
//! different sizes ([`SlotClass`]), and a store's RAM slots are counted with the file's
//! blocks its reads cover. What passes between the models is memory, in the pieces both
//! tiers already give back and take again (the RAM tier's pieces, `elastic.rs`; the VRAM
//! tier's, `vram.rs`): the watch over the machine's memory (`ram/machine.rs`) and the one over
//! the devices' (`crate::vram`) decide what all the tiers of a place may hold together, and
//! this pool divides it among them ([`divide`]). A model takes what another gives where both
//! have their slots (the same device, or RAM), each into slots of its own sizes.
//!
//! - **The floor of a model** is its hot set: per layer, the fewest experts that took half of
//!   the layer's picks by the store's heat (seeded from the usage profile at the start, #282,
//!   and following the model's own picks after). It lies in VRAM as far as the layer's slots
//!   there hold it, and the rest in RAM, each counted in that tier's slots (a RAM slot with
//!   the blocks of the file its read covers and its share of the page its piece is rounded
//!   to). The floors are served first: a model that is used in turn with another keeps its hot
//!   set and finds it again when it is asked.
//! - **The heat of a model** is the steps it ran, aged on one clock for all: every 32 steps of
//!   any model all heat is multiplied by 0.9, as the store ages the heat of its experts
//!   ([`StoreConfig::HEAT_DECAY`](super::StoreConfig::HEAT_DECAY)). Nothing ages while no
//!   model runs. What is above the floors is divided by it: the model in use gets nearly all of
//!   it, an idle one keeps its floor.
//! - **Loans across models.** What a model holds above its even share (what each would hold
//!   with the same heat) is on loan from the others: when one of them is asked again its heat
//!   grows with its steps, its share with it, and the model that holds the loan gives it back
//!   the way a tier gives memory back to the machine, between its steps, its coldest experts
//!   first.
//!
//! - **By value per byte** (#211): above the floors a byte goes to the model where it spares
//!   the process most a step: what the next slot of that model spares its step ([`Worth`]: an
//!   expert's expected picks times what the tier below costs it, which each store tells the
//!   pool with its floors) times the model's share of the steps (its heat). Only what no model
//!   measured a worth for goes by heat alone.
//!
//! One model gets what it can use of the target, as before.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use ares_core::units::Bytes;

use super::{ExpertStore, SlotDevice};

/// Where a tier holds memory: host RAM, or a device by its driver's ordinal (as the watch over
/// the devices names them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Place {
    Ram,
    Device(u32),
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ram => write!(f, "RAM"),
            Self::Device(ordinal) => write!(f, "device {ordinal}"),
        }
    }
}

/// Slots of one size that a model holds in one place: its experts' bytes in the layout of
/// that tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotClass {
    pub place: Place,
    pub slot_bytes: u64,
    pub slots: u32,
}

/// What the bytes a model could hold in a place spare a step, per byte (#211): steps of
/// `(bytes, per byte)`, the most worth first, from its hottest expert there on (the store's
/// `tell_worth`). Its floor is the first bytes of it.
pub type Worth = Arc<[(u64, f64)]>;

/// What one model asks of a place, for [`divide`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Claim {
    /// The most it can use above what it never gives up.
    pub want: u64,
    /// Its hot set above that: served before any heat counts.
    pub floor: u64,
    /// Its heat across models.
    pub heat: f64,
    /// What its bytes there spare a step, where it has measured that.
    pub worth: Option<Worth>,
}

/// Divides `target` bytes of a place among the models of `claims`: each its floor first, as
/// far as it wants it (evenly where the floors do not fit), then by value per byte across the
/// models where they measured it (#211, `by_worth`), then the rest by heat, each at most what
/// it wants and what one cannot use going to the others; by even shares where no model has
/// heat. A model alone gets what it wants of `target`.
pub fn divide(target: u64, claims: &[Claim]) -> Vec<u64> {
    let floors: Vec<u64> = claims.iter().map(|c| c.floor.min(c.want)).collect();
    let floors_sum: u64 = floors.iter().sum();
    if floors_sum >= target {
        return crate::ram::share(target, &floors);
    }
    let mut given = floors;
    let mut left = target - floors_sum;
    if claims.len() > 1 {
        left -= by_worth(left, claims, &mut given);
    }
    loop {
        let open: Vec<usize> = (0..claims.len()).filter(|i| given[*i] < claims[*i].want).collect();
        if open.is_empty() || left == 0 {
            return given;
        }
        let heat: f64 = open.iter().map(|i| claims[*i].heat.max(0.0)).sum();
        let weight = |i: usize| {
            if heat > 0.0 { claims[i].heat.max(0.0) / heat } else { 1.0 / open.len() as f64 }
        };
        let mut moved = 0;
        let start = left;
        for i in &open {
            let portion = ((start as f64 * weight(*i)) as u64).min(left);
            let more = portion.min(claims[*i].want - given[*i]);
            given[*i] += more;
            left -= more;
            moved += more;
        }
        if moved == 0 {
            // What rounding left: to the hottest open model, as far as it can use it.
            let i = open
                .iter()
                .copied()
                .max_by(|a, b| weight(*a).total_cmp(&weight(*b)).then(b.cmp(a)))
                .unwrap_or(open[0]);
            let more = left.min(claims[i].want - given[i]);
            given[i] += more;
            left -= more;
        }
    }
}

/// `worth` past its first `bytes`: what the bytes after those spare.
pub(crate) fn worth_past(worth: &Worth, bytes: u64) -> Worth {
    let mut skip = bytes;
    let mut out = Vec::with_capacity(worth.len());
    for (b, per_byte) in worth.iter() {
        let past = b.saturating_sub(skip);
        skip = skip.saturating_sub(*b);
        if past > 0 {
            out.push((past, *per_byte));
        }
    }
    out.into()
}

/// Gives up to `left` bytes above the floors already in `given` to the models of `claims` by
/// value per byte (#211): each next byte to the model whose next step of [`Worth`] spares the
/// process most a step, that is what it spares the model's step times the model's share of the
/// steps (its heat over all heat, even without heat), each at most what it wants. A model's
/// floor is the first bytes of its worth. Models that measured no worth take nothing here.
/// Returns the bytes given.
fn by_worth(left: u64, claims: &[Claim], given: &mut [u64]) -> u64 {
    let heat: f64 = claims.iter().map(|c| c.heat.max(0.0)).sum();
    let share = |c: &Claim| {
        if heat > 0.0 { c.heat.max(0.0) / heat } else { 1.0 / claims.len() as f64 }
    };
    // Each model's steps beyond what it was given, worth per byte to the process.
    let mut steps: Vec<std::collections::VecDeque<(u64, f64)>> = claims
        .iter()
        .zip(given.iter())
        .map(|(c, had)| {
            let mut skip = *had;
            let mut out = std::collections::VecDeque::new();
            for (bytes, per_byte) in c.worth.iter().flat_map(|w| w.iter()) {
                let past = bytes.saturating_sub(skip);
                skip = skip.saturating_sub(*bytes);
                if past > 0 && *per_byte > 0.0 {
                    out.push_back((past, per_byte * share(c)));
                }
            }
            out
        })
        .collect();
    let mut room = left;
    while room > 0 {
        let next = (0..claims.len())
            .filter(|i| given[*i] < claims[*i].want)
            .filter_map(|i| steps[i].front().map(|(_, v)| (i, *v)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        let Some((i, _)) = next else { break };
        let (bytes, value) = steps[i].pop_front().expect("a step");
        let take = bytes.min(room).min(claims[i].want - given[i]);
        given[i] += take;
        room -= take;
        if take < bytes {
            steps[i].push_front((bytes - take, value));
        }
    }
    left - room
}

/// How the heat of a model ages: by [`StoreConfig::HEAT_DECAY`](super::StoreConfig::HEAT_DECAY)
/// every [`StoreConfig::DECAY_EVERY`](super::StoreConfig::DECAY_EVERY) steps of the pool's
/// models together.
const DECAY: f64 = super::StoreConfig::HEAT_DECAY as f64;
const DECAY_EVERY: u64 = super::StoreConfig::DECAY_EVERY;

/// The least time between two lines of the log about one model, unless it joins or leaves.
const LOG_EVERY: Duration = Duration::from_secs(10);

/// What a model has of one place, as the watches last saw it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// Bytes it holds there that can go, and the most it can hold.
    pub held: u64,
    pub most: u64,
    /// What it may hold now, and its floor.
    pub allowed: u64,
    pub floor: u64,
}

impl Held {
    /// The allowance has fallen to the floor, or it holds more than it may: a line about it
    /// says why.
    fn pressed(&self) -> bool {
        self.allowed <= self.floor || self.held > self.allowed
    }
}

/// Who holds the RAM limit of a model's tier ([`PoolSeat::name_ram_holders`]), asked only for
/// a line of the log.
#[derive(Clone)]
struct RamHolders(Arc<dyn Fn() -> Option<String> + Send + Sync>);

impl std::fmt::Debug for RamHolders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RamHolders")
    }
}

#[derive(Debug)]
struct Member {
    id: u64,
    name: String,
    heat: f64,
    classes: Vec<SlotClass>,
    floors: Vec<(Place, u64)>,
    /// What its bytes in each place spare a step ([`Worth`]).
    worth: Vec<(Place, Worth)>,
    held: Vec<(Place, Held)>,
    /// When the log last named it, and what it was allowed then.
    logged: Option<(Instant, Vec<(Place, u64)>)>,
    ram_holders: Option<RamHolders>,
}

impl Member {
    fn floor(&self, place: Place) -> u64 {
        self.floors.iter().find(|(p, _)| *p == place).map_or(0, |(_, b)| *b)
    }
}

#[derive(Debug, Default)]
struct State {
    members: Vec<Member>,
    next: u64,
    /// Steps of all models, the clock heat ages by.
    steps: u64,
}

type Log = Arc<dyn Fn(String) + Send + Sync>;

/// The pool of a process's expert tiers: see the module documentation of `expert_store::pool`.
#[derive(Default)]
pub struct ExpertPool {
    state: Mutex<State>,
    log: Mutex<Option<Log>>,
}

impl std::fmt::Debug for ExpertPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertPool").field("state", &*self.state()).finish_non_exhaustive()
    }
}

impl ExpertPool {
    /// A pool of its own (for tests and tools); the engine's models share [`ExpertPool::system`].
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The pool every model of this process joins.
    pub fn system() -> Arc<Self> {
        static POOL: OnceLock<Arc<ExpertPool>> = OnceLock::new();
        POOL.get_or_init(Self::new).clone()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Where the pool writes who holds what: the server's log.
    pub fn on_log(&self, log: Log) {
        *self.log.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
    }

    fn say(&self, line: String) {
        if let Some(log) = self.log.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            log(line);
        }
    }

    /// A model named `name` with slots of `classes` joins the pool; it leaves when the seat
    /// is dropped.
    pub fn join(self: &Arc<Self>, name: &str, classes: Vec<SlotClass>) -> Arc<PoolSeat> {
        let id = {
            let mut state = self.state();
            let id = state.next;
            state.next += 1;
            state.members.push(Member {
                id,
                name: name.to_owned(),
                heat: 0.0,
                classes,
                floors: Vec::new(),
                worth: Vec::new(),
                held: Vec::new(),
                logged: None,
                ram_holders: None,
            });
            id
        };
        let seat = Arc::new(PoolSeat { pool: self.clone(), id });
        self.say(format!(
            "expert pool: {name} joins with slots of {}{}",
            seat.classes_text(),
            match self.models() {
                1 => String::new(),
                n => format!("; {n} models share the pool"),
            }
        ));
        seat
    }

    /// The models in the pool.
    pub fn models(&self) -> usize {
        self.state().members.len()
    }

    /// What the models hold in `place` above their floors, as the watches last saw it: what a
    /// load of another model can count on there once they have given it.
    pub fn above_floors(&self, place: Place) -> u64 {
        self.state()
            .members
            .iter()
            .filter_map(|m| m.held.iter().find(|(p, _)| *p == place))
            .map(|(_, h)| h.held.saturating_sub(h.floor))
            .sum()
    }

    /// What the models hold in `place`, as the watches last saw it.
    pub fn held(&self, place: Place) -> u64 {
        self.state()
            .members
            .iter()
            .filter_map(|m| m.held.iter().find(|(p, _)| *p == place))
            .map(|(_, h)| h.held)
            .sum()
    }

    /// The share of each model's heat in the pool, by name, for logs and tests.
    pub fn heat_shares(&self) -> Vec<(String, f64)> {
        let state = self.state();
        let total: f64 = state.members.iter().map(|m| m.heat).sum();
        state
            .members
            .iter()
            .map(|m| {
                let share = if total > 0.0 { m.heat / total } else { 0.0 };
                (m.name.clone(), share)
            })
            .collect()
    }
}

/// A model's place in the pool: its heat, its floors and what it holds, which the store and
/// the watches tell it.
#[derive(Debug)]
pub struct PoolSeat {
    pool: Arc<ExpertPool>,
    id: u64,
}

impl Drop for PoolSeat {
    fn drop(&mut self) {
        let gone = {
            let mut state = self.pool.state();
            let at = state.members.iter().position(|m| m.id == self.id);
            at.map(|at| state.members.remove(at).name)
        };
        if let Some(name) = gone {
            let left = self.pool.models();
            self.pool.say(format!(
                "expert pool: {name} leaves{}",
                match left {
                    0 => String::new(),
                    n => format!("; {n} {} the pool", if n == 1 { "model holds" } else { "share" }),
                }
            ));
        }
    }
}

impl PoolSeat {
    fn with<T>(&self, f: impl FnOnce(&mut Member, u64) -> T) -> Option<T> {
        let mut state = self.pool.state();
        let steps = state.steps;
        state.members.iter_mut().find(|m| m.id == self.id).map(|m| f(m, steps))
    }

    /// The pool the seat is in.
    pub fn pool(&self) -> &Arc<ExpertPool> {
        &self.pool
    }

    /// The model ran a step: its heat grows, and every model's ages on the pool's clock.
    pub fn stepped(&self) {
        let mut state = self.pool.state();
        state.steps += 1;
        let age = state.steps.is_multiple_of(DECAY_EVERY);
        for member in &mut state.members {
            if member.id == self.id {
                member.heat += 1.0;
            }
            if age {
                member.heat *= DECAY;
            }
        }
    }

    /// The model's heat across models.
    pub fn heat(&self) -> f64 {
        self.with(|m, _| m.heat).unwrap_or(0.0)
    }

    /// The model's hot set from now on, in bytes per place.
    pub fn set_floors(&self, floors: Vec<(Place, u64)>) {
        self.with(|m, _| m.floors = floors);
    }

    /// What the model's bytes in each place spare a step from now on ([`Worth`]).
    pub fn set_worth(&self, worth: Vec<(Place, Worth)>) {
        self.with(|m, _| m.worth = worth);
    }

    /// What the model's bytes in `place` spare a step, where it measured that.
    pub fn worth(&self, place: Place) -> Option<Worth> {
        self.with(|m, _| m.worth.iter().find(|(p, _)| *p == place).map(|(_, w)| w.clone()))
            .flatten()
    }

    /// The model's floor in `place`.
    pub fn floor(&self, place: Place) -> u64 {
        self.with(|m, _| m.floor(place)).unwrap_or(0)
    }

    /// The model's slot classes, changed (a slot class of a place the model gave up).
    pub fn set_classes(&self, classes: Vec<SlotClass>) {
        self.with(|m, _| m.classes = classes);
    }

    /// `who` says who holds the RAM limit of the model's tier ([`PinnedRam::who_holds`]): a
    /// line of the log asks it, outside the pool's lock, when the tier's allowance in RAM has
    /// fallen to its floor or the tier holds more than it may (#361). Only a line asks, so a
    /// look of the machine formats nothing.
    ///
    /// [`PinnedRam::who_holds`]: crate::PinnedRam::who_holds
    pub fn name_ram_holders(&self, who: impl Fn() -> Option<String> + Send + Sync + 'static) {
        self.with(|m, _| m.ram_holders = Some(RamHolders(Arc::new(who))));
    }

    /// A watch saw what the model holds in `place` and decided what it may hold: the pool
    /// keeps it, and says in the log when a model's allowance moved much since it last did.
    pub fn saw(&self, place: Place, held: Held) {
        let line = self.with(|m, _| {
            match m.held.iter_mut().find(|(p, _)| *p == place) {
                Some((_, h)) => *h = held,
                None => m.held.push((place, held)),
            }
            let allowed: Vec<(Place, u64)> = m.held.iter().map(|(p, h)| (*p, h.allowed)).collect();
            let moved = match &m.logged {
                None => true,
                Some((at, before)) => {
                    at.elapsed() >= LOG_EVERY
                        && allowed.iter().any(|(p, now)| {
                            let was = before.iter().find(|(q, _)| q == p).map_or(0, |(_, b)| *b);
                            now.abs_diff(was) > was.max(1) / 8
                        })
                }
            };
            if !moved {
                return None;
            }
            m.logged = Some((Instant::now(), allowed));
            Some(m.name.clone())
        });
        if let Some(Some(name)) = line {
            self.pool.say(self.held_text(&name));
        }
    }

    fn classes_text(&self) -> String {
        self.with(|m, _| {
            let mut parts: Vec<String> = Vec::new();
            for c in &m.classes {
                parts.push(format!("{} x {} in {}", c.slots, Bytes(c.slot_bytes), c.place));
            }
            if parts.is_empty() { "none".to_owned() } else { parts.join(", ") }
        })
        .unwrap_or_default()
    }

    /// One line of the log: what the model holds in every place, its floor there, and why.
    fn held_text(&self, name: &str) -> String {
        let shares = self.pool.heat_shares();
        let share = shares.iter().find(|(n, _)| n == name).map_or(0.0, |(_, s)| *s);
        let many = shares.len() > 1;
        let (mut held, holders) =
            self.with(|m, _| (m.held.clone(), m.ram_holders.clone())).unwrap_or_default();
        held.sort_by_key(|(p, _)| *p);
        // Asked outside the pool's lock: it takes the RAM books' lock.
        let pressed = held.iter().any(|(p, h)| *p == Place::Ram && h.pressed());
        let who = holders.filter(|_| pressed).and_then(|holders| (holders.0)());
        let places = held
            .iter()
            .map(|(p, h)| {
                let why = match &who {
                    Some(who) if *p == Place::Ram => format!("; {who}"),
                    _ => String::new(),
                };
                format!(
                    "{p} {} of {} (may hold {}, its hot set {}{why})",
                    Bytes(h.held),
                    Bytes(h.most),
                    Bytes(h.allowed),
                    Bytes(h.floor)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        if many {
            format!(
                "expert pool: {name} holds {places}; {:.0} % of the recent steps of the pool's \
                 models are its, and what is above the hot sets goes by them",
                share * 100.0
            )
        } else {
            format!("expert pool: {name} holds {places}; it is the pool's only model")
        }
    }
}

/// The share of a layer's picks that its hot set takes: the floor of a model in the pool.
pub const HOT_SHARE: f32 = 0.5;

/// The fewest experts of a layer whose heat, `heat`, takes [`HOT_SHARE`] of the layer's: 0
/// when the layer has none.
pub fn hot_set(heat: &[f32]) -> usize {
    let total: f32 = heat.iter().filter(|h| **h > 0.0).sum();
    if total <= 0.0 {
        return 0;
    }
    let mut sorted: Vec<f32> = heat.iter().copied().filter(|h| *h > 0.0).collect();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut sum = 0.0;
    for (n, h) in sorted.iter().enumerate() {
        sum += h;
        if sum >= HOT_SHARE * total {
            return n + 1;
        }
    }
    sorted.len()
}

impl<D: SlotDevice> ExpertStore<D> {
    /// The store's model takes `seat` in its pool; `ordinals` are the driver's ordinals of the
    /// store's devices, in the store's order. The store tells the seat its slot classes, its
    /// steps ([`ExpertStore::end_step`]) and its hot set whenever its heat ages.
    pub fn join_pool(&mut self, seat: Arc<PoolSeat>, ordinals: Vec<u32>) {
        seat.set_classes(self.slot_classes(&ordinals));
        self.seat = Some((seat, ordinals));
        self.tell_floors();
    }

    /// The store's seat in the pool, once it has joined one.
    pub fn pool_seat(&self) -> Option<&Arc<PoolSeat>> {
        self.seat.as_ref().map(|(seat, _)| seat)
    }

    /// The store's slot classes: one per pool of each tier, the devices named by `ordinals`.
    pub fn slot_classes(&self, ordinals: &[u32]) -> Vec<SlotClass> {
        let place = |d: usize| Place::Device(ordinals.get(d).copied().unwrap_or(d as u32));
        let vram = self.vram.pools.iter().filter(|p| p.slots > 0).map(|p| SlotClass {
            place: place(p.place),
            slot_bytes: p.stride,
            slots: p.slots,
        });
        let ram = self.ram.pools.iter().filter(|p| p.slots > 0).map(|p| SlotClass {
            place: Place::Ram,
            slot_bytes: p.stride,
            slots: p.slots,
        });
        vram.chain(ram).collect()
    }

    /// The store's hot set in bytes per place (`HOT_SHARE` of every layer's picks by the
    /// heat): in VRAM as far as the slots of the layers' pools there hold it as planned, with
    /// all their memory (not the slots that have memory now: a squeeze by other programs or
    /// a load beside does not lower the floor), the rest in RAM, each in that tier's slots (a
    /// RAM slot by the bytes of the region it takes: the file's blocks its read covers and its
    /// share of the page its piece is rounded to); at most what the elastic part of
    /// each tier can hold. A drafter's layers are not in it: their pool never gives memory
    /// back.
    pub fn hot_set_bytes(&self, ordinals: &[u32]) -> Vec<(Place, u64)> {
        let mut vram = vec![0u64; self.devices.len()];
        let mut ram = 0u64;
        // Per pool of VRAM: its layers' hot sets.
        let mut pools = vec![0usize; self.vram.pools.len()];
        let mut hot = vec![0usize; self.layers.len()];
        for (l, g) in self.layers.iter().enumerate() {
            if g.drafter {
                continue;
            }
            hot[l] = hot_set(self.heat.layer(l));
            pools[self.vram.pool_of[l]] += hot[l];
        }
        for (l, g) in self.layers.iter().enumerate() {
            if g.drafter || hot[l] == 0 {
                continue;
            }
            let p = self.vram.pool_of[l];
            let (pool_hot, pool) = (pools[p], &self.vram.pools[p]);
            // What of the pool's hot set its slots cannot hold goes to RAM, from each layer by
            // its part of it.
            let beyond = pool_hot.saturating_sub(pool.slots as usize);
            let in_ram = hot[l] as f64 * beyond as f64 / pool_hot as f64;
            ram += (in_ram * self.ram_slot_room(l) as f64) as u64;
        }
        for (p, pool) in self.vram.pools.iter().enumerate() {
            let in_vram = pools[p].min(pool.slots as usize);
            if let Some(bytes) = vram.get_mut(pool.place) {
                *bytes += in_vram as u64 * pool.stride;
            }
        }
        let (_, ram_most) = self.ram_bytes();
        let mut floors =
            vec![(Place::Ram, ram.min(ram_most.saturating_sub(self.ram_fixed_bytes())))];
        for (d, bytes) in vram.into_iter().enumerate() {
            let ordinal = ordinals.get(d).copied().unwrap_or(d as u32);
            floors.push((Place::Device(ordinal), bytes.min(self.vram_elastic(d).1)));
        }
        floors
    }

    /// Tells the store's seat its hot set as the heat has it now.
    pub(super) fn tell_floors(&self) {
        if let Some((seat, ordinals)) = &self.seat {
            seat.set_floors(self.hot_set_bytes(ordinals));
            // What its bytes spare a step counts only where models share the pool (#211).
            if seat.pool().models() > 1 {
                seat.set_worth(self.worth_curves(ordinals));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claim(want: u64, floor: u64, heat: f64) -> Claim {
        Claim { want, floor, heat, worth: None }
    }

    #[test]
    fn the_hot_set_is_the_fewest_experts_that_take_half_of_the_picks() {
        assert_eq!(hot_set(&[0.0; 8]), 0);
        assert_eq!(hot_set(&[1.0; 8]), 4);
        assert_eq!(hot_set(&[9.0, 1.0, 0.0, 5.0, 5.0]), 2);
        assert_eq!(hot_set(&[0.0, 30.0, 1.0, 1.0]), 1);
    }

    fn worth(steps: &[(u64, f64)]) -> Option<Worth> {
        Some(steps.to_vec().into())
    }

    /// Above the floors a byte goes to the model where it spares the process most a step
    /// (#211): what it spares that model's step times the model's share of the steps.
    #[test]
    fn a_worth_past_its_first_bytes_starts_inside_a_step() {
        let w = worth(&[(40, 10.0), (60, 0.1)]).unwrap();
        assert_eq!(&*worth_past(&w, 0), &[(40, 10.0), (60, 0.1)]);
        assert_eq!(&*worth_past(&w, 30), &[(10, 10.0), (60, 0.1)]);
        assert_eq!(&*worth_past(&w, 40), &[(60, 0.1)]);
        assert!(worth_past(&w, 200).is_empty());
    }

    #[test]
    fn above_the_floors_a_byte_goes_where_it_spares_most_a_step() {
        let a = Claim { worth: worth(&[(40, 10.0), (60, 0.1)]), ..claim(100, 0, 1.0) };
        let b = Claim { worth: worth(&[(100, 1.0)]), ..claim(100, 0, 1.0) };
        assert_eq!(divide(100, &[a.clone(), b.clone()]), [40, 60], "by heat it was [50, 50]");
        // A floor is the first bytes of a model's worth.
        let a_floor = Claim { floor: 20, ..a.clone() };
        assert_eq!(divide(100, &[a_floor, b.clone()]), [40, 60]);
        // The model that runs most: its bytes spare the process more.
        let busy = Claim { worth: worth(&[(100, 1.0)]), ..claim(100, 0, 9.0) };
        let idle = Claim { worth: worth(&[(100, 5.0)]), ..claim(100, 0, 1.0) };
        assert_eq!(divide(100, &[busy, idle]), [100, 0], "by heat it was [90, 10]");
        // A model that measured no worth gets what the others leave, by heat.
        let none = claim(100, 0, 1.0);
        assert_eq!(divide(150, &[a.clone(), none.clone()]), [100, 50]);
        // Alone, a model gets what it wants, whatever its worth.
        assert_eq!(divide(100, &[Claim { want: 60, ..a }]), [60]);
        // Room beyond every worth goes by heat as before.
        let short = Claim { worth: worth(&[(10, 1.0)]), ..claim(100, 0, 1.0) };
        assert_eq!(divide(100, &[short, none]), [55, 45]);
    }

    #[test]
    fn one_model_gets_what_it_wants_of_the_target() {
        assert_eq!(divide(100, &[claim(60, 30, 0.0)]), [60]);
        assert_eq!(divide(100, &[claim(160, 30, 5.0)]), [100]);
        assert_eq!(divide(0, &[claim(160, 30, 5.0)]), [0]);
        assert_eq!(divide(7, &[]), Vec::<u64>::new());
    }

    #[test]
    fn without_heat_or_floors_the_division_is_the_even_share() {
        for (target, wants) in
            [(90, vec![100, 100, 100]), (90, vec![10, 100, 100]), (5, vec![3, 3])]
        {
            let claims: Vec<Claim> = wants.iter().map(|w| claim(*w, 0, 0.0)).collect();
            assert_eq!(divide(target, &claims), crate::ram::share(target, &wants));
        }
    }

    #[test]
    fn floors_come_first_and_the_rest_goes_by_heat() {
        // The busy model gets the rest above both floors; the idle one keeps its floor.
        assert_eq!(divide(100, &[claim(100, 20, 99.0), claim(100, 10, 0.0)]), [90, 10]);
        // Shares of heat: 3 to 1 of the 60 above the floors.
        assert_eq!(divide(100, &[claim(100, 20, 3.0), claim(100, 20, 1.0)]), [65, 35]);
        // What the busy one cannot use goes to the other.
        assert_eq!(divide(100, &[claim(40, 20, 99.0), claim(100, 10, 1.0)]), [40, 60]);
        // A floor above what a model wants counts as what it wants.
        assert_eq!(divide(100, &[claim(5, 20, 0.0), claim(100, 10, 1.0)]), [5, 95]);
    }

    #[test]
    fn floors_that_do_not_fit_are_shared_evenly() {
        assert_eq!(divide(30, &[claim(100, 40, 99.0), claim(100, 40, 0.0)]), [15, 15]);
        assert_eq!(divide(30, &[claim(100, 10, 99.0), claim(100, 40, 0.0)]), [10, 20]);
    }

    #[test]
    fn the_division_gives_out_the_whole_target_it_can() {
        let claims = [claim(1000, 3, 1.0), claim(1000, 0, 1.0), claim(1000, 1, 1.0)];
        for target in [0, 1, 2, 7, 100, 2999, 3000, 5000] {
            let given = divide(target, &claims);
            assert_eq!(given.iter().sum::<u64>(), target.min(3000), "{target}: {given:?}");
            assert!(given.iter().zip(&claims).all(|(g, c)| *g <= c.want));
        }
    }

    #[test]
    fn heat_follows_the_steps_on_one_clock_and_ages_while_others_run() {
        let pool = ExpertPool::new();
        let a = pool.join("a", Vec::new());
        let b = pool.join("b", Vec::new());
        assert_eq!(pool.models(), 2);
        for _ in 0..64 {
            b.stepped();
        }
        // a runs alone for long: b's heat ages with a's steps, and a's grows to nearly all.
        for _ in 0..(DECAY_EVERY * 40) {
            a.stepped();
        }
        let shares = pool.heat_shares();
        assert!(shares[0].1 > 0.97 && shares[1].1 < 0.03, "{shares:?}");
        // Nothing ages while no model runs.
        let before = b.heat();
        assert_eq!(b.heat(), before);
        // b asked again: its share comes back with its steps.
        for _ in 0..(DECAY_EVERY * 10) {
            b.stepped();
        }
        let shares = pool.heat_shares();
        assert!(shares[1].1 > 0.5, "{shares:?}");
        drop(a);
        assert_eq!(pool.models(), 1);
    }

    #[test]
    fn a_seat_says_what_its_model_holds_above_its_floor() {
        let pool = ExpertPool::new();
        let a = pool.join("a", vec![SlotClass { place: Place::Ram, slot_bytes: 4, slots: 10 }]);
        let b = pool.join("b", Vec::new());
        a.set_floors(vec![(Place::Ram, 12), (Place::Device(1), 8)]);
        assert_eq!(a.floor(Place::Device(1)), 8);
        assert_eq!(b.floor(Place::Ram), 0);
        a.saw(Place::Ram, Held { held: 40, most: 40, allowed: 40, floor: 12 });
        b.saw(Place::Ram, Held { held: 10, most: 80, allowed: 10, floor: 0 });
        a.saw(Place::Device(1), Held { held: 30, most: 30, allowed: 30, floor: 8 });
        assert_eq!(pool.above_floors(Place::Ram), 28 + 10);
        assert_eq!(pool.above_floors(Place::Device(1)), 22);
        assert_eq!(pool.above_floors(Place::Device(0)), 0);
        assert_eq!(pool.held(Place::Ram), 50);
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = lines.clone();
        pool.on_log(Arc::new(move |line| sink.lock().unwrap().push(line)));
        drop(b);
        let lines = lines.lock().unwrap();
        assert!(lines.iter().any(|l| l.contains("b leaves; 1 model holds the pool")), "{lines:?}");
    }

    /// #361: when the tier's allowance falls to its floor (or the tier holds more than it
    /// may), the pool's line names who holds the RAM limit, as [`PinnedRam::who_holds`]
    /// says, so the log says why the tier is told to give memory back. Only a line asks who
    /// holds it: a look that writes no line, or a line with room enough, formats nothing.
    ///
    /// [`PinnedRam::who_holds`]: crate::PinnedRam::who_holds
    #[test]
    fn a_model_at_its_floor_logs_who_holds_the_ram_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = ExpertPool::new();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = lines.clone();
        pool.on_log(Arc::new(move |line| sink.lock().unwrap().push(line)));
        let who = "the limit is 100 B; the buffers hold 40 B, the tier of experts 48 B";
        let asked = Arc::new(AtomicUsize::new(0));
        let seat = |name: &str| {
            let seat =
                pool.join(name, vec![SlotClass { place: Place::Ram, slot_bytes: 4, slots: 10 }]);
            seat.set_floors(vec![(Place::Ram, 12)]);
            let asked = asked.clone();
            seat.name_ram_holders(move || {
                asked.fetch_add(1, Ordering::SeqCst);
                Some(who.to_owned())
            });
            seat
        };
        // Room enough: the line does not ask; then the floor, inside the time between two
        // lines: no line, and nothing asked.
        let a = seat("a");
        a.saw(Place::Ram, Held { held: 40, most: 88, allowed: 40, floor: 12 });
        a.saw(Place::Ram, Held { held: 48, most: 88, allowed: 12, floor: 12 });
        assert_eq!(asked.load(Ordering::SeqCst), 0, "{:?}", lines.lock().unwrap());
        // At the floor, a line: it names who holds the limit.
        let b = seat("b");
        b.saw(Place::Ram, Held { held: 48, most: 88, allowed: 12, floor: 12 });
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        let lines = lines.lock().unwrap();
        assert!(
            lines.iter().any(|l| l.contains("b holds RAM")
                && l.contains("may hold 12 B, its hot set 12 B")
                && l.contains(who)),
            "the pool line names who holds the limit at the floor: {lines:?}"
        );
        assert!(
            lines.iter().filter(|l| l.contains("a holds RAM")).all(|l| !l.contains(who)),
            "{lines:?}"
        );
    }
}
