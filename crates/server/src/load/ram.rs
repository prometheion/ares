//! Host RAM: one limit for the engine, whichever model it runs (`--ram`, or
//! all the machine has), and below it the machine's memory, which the engine
//! follows.
//!
//! What the engine needs to run at all is taken from the limit first: its
//! step buffers and what a model or the prompt cache cannot do without (the
//! image tower's weights in RAM, a token embedding table in page-locked
//! memory, the checkpoint places the prompt cache always keeps, the pages and
//! checkpoints on their way to the prompt cache on SSD). A limit below their sum is refused, and the
//! refusal names every share. The rest goes to the tier of experts first,
//! where the model has one, and to the prompt cache in RAM.

use std::sync::{Arc, OnceLock};

use ares_core::units::Bytes;
use ares_runtime::{Machine, Meminfo, Model, SsdConfig, SsdLog, required_ram};

use super::host_heap::HeapCap;
use super::{LoadError, refuse, short};
use crate::models::Site;
use crate::plan::{self, CELLS_PER_PAGE, LoadOptions, RamFrom};

static MACHINE: OnceLock<Arc<Machine>> = OnceLock::new();

/// The watch over the machine's memory that the engines of this process
/// follow: the machine itself ([`Machine::system`]), unless [`follow`] named
/// another before the first model was loaded.
pub fn machine() -> Arc<Machine> {
    MACHINE.get_or_init(Machine::system).clone()
}

/// What the engine may lock, for a plan made before the model is built: `limit` (`--ram`), or
/// what the machine has available less its headroom, under the cap of the devices' host heap on
/// Vulkan (`heap`, [`HeapCap`]); and what decided it.
pub(crate) fn lockable(limit: Option<u64>, heap: Option<&HeapCap>) -> (u64, RamFrom) {
    let (ram, from) = match limit {
        Some(ram) => (ram, RamFrom::Named),
        None => {
            let machine = machine();
            let available = machine.available().or_else(Meminfo::total).unwrap_or(0);
            (available.saturating_sub(machine.headroom()), RamFrom::Machine)
        }
    };
    cut_lockable((ram, from), heap)
}

/// `ram`, decided by `from`, cut to the cap of the devices' host heap (`heap`): then the heap
/// decided it.
fn cut_lockable((ram, from): (u64, RamFrom), heap: Option<&HeapCap>) -> (u64, RamFrom) {
    match HeapCap::cut(heap, ram) {
        cut if cut < ram => (cut, RamFrom::Heap),
        _ => (ram, from),
    }
}

/// The bytes of checkpoints a context plan keeps beside K and V: the places the prompt cache never
/// gives up, and with `--cache` on a pool the ones in transit to the drive and back, which are the
/// same RAM there ([`Budget::cut_to`]).
pub(crate) fn checkpoints_kept(
    checkpoint: u64,
    parallel: u32,
    drive: bool,
    heap: Option<&HeapCap>,
) -> u64 {
    let floor = checkpoint * u64::from(ares_runtime::floor_places(parallel, drive));
    let transit = match drive && heap.is_some_and(|heap| heap.pool.is_some()) {
        true => SsdConfig::planned_ram(checkpoint, 0),
        false => 0,
    };
    floor + transit
}

/// Makes the engines of this process follow `machine`. For a test or a tool
/// that gives the engine a memory of its own to follow (a machine with less
/// than this one has, say); the server never calls it. Returns false, and
/// changes nothing, once a watch is in use.
pub fn follow(machine: Arc<Machine>) -> bool {
    MACHINE.set(machine).is_ok()
}

/// What the limit leaves, beyond what the engine needs to run, is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rest {
    /// The prompt cache in RAM: a model without experts.
    Cache,
    /// The tier of experts first, then the prompt cache in RAM.
    Experts,
}

/// The engine's host RAM, decided: the limit and what is taken from it.
pub(crate) struct Budget {
    /// The most RAM the engine may use.
    pub ram: u64,
    /// The cap of the devices' host heap on what of it is page-locked for them, where it is below
    /// the limit: what of the tier of experts does not fit there takes ordinary RAM (#568).
    visible: Option<u64>,
    /// Why the limit is what it is, for the log.
    why: String,
    /// What the engine page-locks to run ([`required_ram`]): its step
    /// buffers, `table` and `tower` included.
    pub required: u64,
    /// The token embedding table and the rows of a step, where they lie in
    /// page-locked RAM.
    table: u64,
    /// The image tower's weights, where they lie in page-locked RAM.
    tower: u64,
    /// One checkpoint of recurrent state over all devices.
    checkpoint: u64,
    /// The checkpoint places the prompt cache always keeps.
    places: u32,
    /// What the prompt cache keeps whatever the machine has: a checkpoint
    /// place as the devices lock it ([`ares_runtime::PrefixCache::floor_bytes`]), and with
    /// a store on SSD the pages that state passes through.
    pub floor: u64,
    /// Ordinary memory for checkpoints in transit to the store on SSD and
    /// back, at their most.
    transit: u64,
    /// The prompt cache's level on SSD, when `--cache` names a directory.
    pub ssd: Option<SsdConfig>,
    /// Whether the store on SSD takes this model's state.
    durable: bool,
    rest: Rest,
}

impl Budget {
    /// What the model takes of the server's limit (`Unit::ram`): its limit, or where it shares
    /// the server's limit with others ([`Site::shared`]) what it locks to run, its prompt
    /// cache's floor included, and the ordinary memory of the prompt cache's buffers to SSD;
    /// with that ordinary memory alone (`Unit::ordinary`), which is outside the engine's
    /// page-locked books.
    pub fn takes(&self, site: &Site) -> (u64, u64) {
        match site.shared {
            Some(_) => (self.required + self.floor + self.transit, self.transit),
            None => (self.ram, 0),
        }
    }

    /// The budget of `model` for `parallel` sequences at `site`, with the
    /// limit and the prompt cache's directory of `options`. Of the model's
    /// page-locked memory, `table` is its token embedding table and `tower`
    /// the image tower's weights (0 where they are not there). On Vulkan what
    /// the engine page-locks is cut to the cap of the devices' host heap
    /// (`heap`, [`HeapCap`]). Refused when the limit is below what the engine
    /// needs to run.
    pub(crate) fn of(
        model: &dyn Model,
        options: &LoadOptions,
        site: &Site,
        parallel: u32,
        (table, tower): (u64, u64),
        rest: Rest,
        heap: Option<&HeapCap>,
    ) -> Result<Self, LoadError> {
        let required = required_ram(model, parallel, plan::CELLS_PER_PAGE);
        let cache = model.prefix_cache();
        let checkpoint = cache.as_ref().map_or(0, |cache| cache.bytes());
        // The prompt cache on SSD moves state through RAM on its way to the
        // drive and back: with a directory for it, a few pages join the
        // checkpoint place in the floor. And it copies checkpoints out of
        // their places into buffers of ordinary memory, which the engine
        // holds once they are in use: they are not page-locked, so they are
        // not in the books of page-locked memory, and they count against the
        // limit here.
        let ssd = options.cache.as_ref().map(|dir| SsdConfig {
            write_budget: options.cache_write_budget,
            log: Some(SsdLog(Arc::new(|warn, line| match warn {
                true => tracing::warn!("{line}"),
                false => tracing::info!("{line}"),
            }))),
            ..SsdConfig::new(dir, options.cache_size.unwrap_or(plan::DEFAULT_CACHE_SIZE))
        });
        let durable = ssd.as_ref().and_then(|_| model.durable(CELLS_PER_PAGE));
        let transit = durable.as_ref().map_or(0, SsdConfig::transit_ram);
        // The places the cache keeps whatever the machine has, as the
        // devices lock it: a chunk of places where places share one (#78).
        let place =
            cache.as_ref().map_or(0, |cache| cache.floor_bytes(parallel, durable.is_some()));
        let floor = place + durable.as_ref().map_or(0, SsdConfig::floor_pages);
        let mut budget = Self {
            ram: 0,
            visible: None,
            why: String::new(),
            required,
            table,
            tower,
            checkpoint,
            places: ares_runtime::floor_places(parallel, durable.is_some()),
            floor,
            transit,
            ssd,
            durable: durable.is_some(),
            rest,
        };
        let (ram, why) = ram_limit_of(options, site, &budget.needs(), budget.nothing())?;
        (budget.ram, budget.why) = (ram, why);
        if let Some(cap) = heap {
            budget.cut_to(cap, site, options.ram.is_some())?;
        }
        Ok(budget)
    }

    /// Cuts what the engine page-locks to the cap of the devices' host heap on Vulkan, and says
    /// so in one line (`named`: whether `--ram` named the limit). The limit of a mixture stays: its
    /// tier of experts goes on in ordinary RAM, which the devices do not reach; but on a pool the
    /// device shares with the host, whose cap holds all RAM of the engine. Refused when the cap is
    /// below what the engine needs to run, which beside other models at `site` is no room (theirs
    /// may be what the cap left out).
    fn cut_to(&mut self, cap: &HeapCap, site: &Site, named: bool) -> Result<(), LoadError> {
        // On a pool the ordinary memory in transit is the same RAM; on a heap of its own it is
        // on top of the page-locked cap.
        let over = if cap.pool.is_some() { 0 } else { self.transit };
        if self.lockable() + self.transit - over <= cap.cap {
            tracing::info!(
                "plan: page-locked RAM, at most {}, is within the devices' host heap: {}",
                Bytes(self.lockable()),
                cap.why()
            );
            return Ok(());
        }
        let ram = cap.cap + over;
        let needs = self.needs();
        if ram < needs.iter().map(|(_, bytes)| bytes).sum() {
            let refused = refuse(format!("{}; {}", plan::too_little_ram(ram, &needs), cap.why()));
            return Err(short(site, refused));
        }
        // A pool has no RAM past its cap: what the engine holds there is the device's memory too.
        if self.rest == Rest::Experts && cap.pool.is_none() {
            tracing::info!(
                "plan: of the {} the engine may hold, {} at most are page-locked: {}. What of the \
                 tier of experts does not fit there lies in ordinary RAM, which the devices do \
                 not reach: the CPU computes those experts where they lie, and one that goes to \
                 a device is copied through page-locked memory",
                Bytes(self.lockable()),
                Bytes(cap.cap),
                cap.why()
            );
            self.why = format!(
                "{}; at most {} of it page-locked for the devices",
                self.why,
                Bytes(cap.cap)
            );
            self.visible = Some(cap.cap);
            return Ok(());
        }
        let page_locked = ram - self.transit;
        tracing::info!(
            "plan: page-locked RAM is cut from {} to {} ({}): {}",
            Bytes(self.lockable()),
            Bytes(page_locked),
            match named {
                true => "--ram is cut to it",
                false => "the limit of what the machine has is cut to it",
            },
            cap.why()
        );
        self.why = format!("{}; cut to the devices' host heap", self.why);
        self.ram = ram;
        Ok(())
    }

    /// What the rest of the limit is for.
    pub(crate) fn rest(&self) -> Rest {
        self.rest
    }

    /// What the engine may hold beside the buffers in transit: page-locked, but for what of the
    /// tier of experts lies past the cap of the devices' host heap.
    pub(crate) fn lockable(&self) -> u64 {
        self.ram - self.transit
    }

    /// What of it may be memory the devices reach, where their host heap has a cap below it.
    pub(crate) fn visible(&self) -> Option<u64> {
        self.visible
    }

    /// The most the engine page-locks for the devices.
    pub(crate) fn page_locked(&self) -> u64 {
        self.visible.unwrap_or_else(|| self.lockable())
    }

    /// What the limit leaves the tier of experts and the prompt cache in page-locked RAM: the most
    /// the prompt cache can hold.
    pub(crate) fn cache_ram(&self) -> u64 {
        self.page_locked() - self.required
    }

    /// The engine's own step buffers.
    fn step_buffers(&self) -> u64 {
        self.required - self.table - self.tower
    }

    /// What the engine needs to run, by what it is for.
    fn needs(&self) -> Vec<(&'static str, u64)> {
        let mut needs = vec![("its step buffers", self.step_buffers())];
        if self.tower > 0 {
            needs.push((
                "the image tower's weights, which lie in page-locked RAM (--mmproj-weights ram)",
                self.tower,
            ));
        }
        if self.table > 0 {
            needs.push((
                "the token embedding table and the rows of a step, which lie in page-locked RAM \
                 and not on a device",
                self.table,
            ));
        }
        match (self.floor, self.durable, self.rest) {
            (0, _, _) => {}
            (_, true, _) => needs.push((
                "the checkpoints of recurrent state the prompt cache always keeps (three with \
                 --cache) and the pages on their way to the prompt cache on SSD or back \
                 (page-locked)",
                self.floor,
            )),
            (_, false, Rest::Cache) => needs.push((
                "the checkpoints of recurrent state (one for each request that can run at once \
                 and two more), which the prompt cache in RAM keeps whatever the machine has \
                 (page-locked)",
                self.floor,
            )),
            (_, false, Rest::Experts) => needs.push((
                "the checkpoints of recurrent state (one for each request that can run at once \
                 and two more), which the prompt cache in RAM keeps whatever the tier of experts \
                 holds (page-locked)",
                self.floor,
            )),
        }
        if self.transit > 0 {
            needs.push((
                "the checkpoints in transit to the prompt cache on SSD and back, at their most \
                 (ordinary memory, taken as it is first used)",
                self.transit,
            ));
        }
        needs
    }

    /// What is not spared when the machine reports no memory.
    fn nothing(&self) -> &'static str {
        match self.rest {
            Rest::Cache => "none is spared for the prompt cache in RAM",
            Rest::Experts => "the tier of experts gets nothing beyond the step buffers",
        }
    }

    /// The plan's line of the RAM in the log.
    pub(crate) fn log(&self) {
        let transit = match self.transit {
            0 => String::new(),
            bytes => format!(
                ", at most {} for checkpoints in transit between RAM and the prompt cache's \
                 store on SSD (ordinary memory, taken as it is first used)",
                Bytes(bytes)
            ),
        };
        let said = match self.rest {
            Rest::Cache => format!(
                "plan: RAM, at most {} for the engine ({}): {} for its step buffers{}{transit}, \
                 the rest for the prompt cache in RAM, the pages that left the devices and \
                 checkpoints of recurrent state, {} each over all devices, {}; the memory is \
                 page-locked as pages leave the devices and checkpoints are taken, and the \
                 coldest are given up when the machine needs it{}",
                Bytes(self.ram),
                self.why,
                Bytes(self.step_buffers()),
                match self.table {
                    0 => String::new(),
                    bytes => format!(
                        ", {} for the token embedding table and the rows of a step (locked at \
                         load)",
                        Bytes(bytes)
                    ),
                },
                Bytes(self.checkpoint),
                match self.checkpoint {
                    0 => "none for this model".to_owned(),
                    bytes => format!("room for {}", self.cache_ram() / bytes),
                },
                match (self.floor, self.durable) {
                    (0, _) => String::new(),
                    (_, true) => format!(
                        ", down to {} that state passes through on its way to the prompt cache's \
                         store on SSD and back, {} checkpoint places as the devices lock them \
                         and pages, which are kept whatever the machine has; only what leaves \
                         RAM is written there, and what is worth keeping when the model is \
                         unloaded",
                        Bytes(self.floor),
                        self.places
                    ),
                    (_, false) => format!(
                        ", down to {}, {} checkpoint places as the devices lock them (one for \
                         each request that can run at once and two more; a chunk of places where \
                         places are small), which are kept whatever the machine has",
                        Bytes(self.floor),
                        self.places
                    ),
                }
            ),
            Rest::Experts => format!(
                "plan: RAM, at most {} for the engine ({}): {} for its step buffers{transit}, the \
                 rest for the tier of experts first, which holds the experts that have no slot in \
                 VRAM as far as the memory goes, gives pieces back when the machine needs them, \
                 the coldest experts of every layer with them, and takes them again when the \
                 memory is free; the prompt cache in RAM has what the tier leaves, for pages \
                 that left the devices and checkpoints of recurrent state of {} each over all \
                 devices{}",
                Bytes(self.ram),
                self.why,
                Bytes(self.step_buffers()),
                Bytes(self.checkpoint),
                match (self.floor, self.durable) {
                    (0, _) => String::new(),
                    (bytes, true) => format!(
                        ", and {} that state passes through on its way to the prompt cache's \
                         store on SSD and back, {} checkpoint places as the devices lock them \
                         and pages, which the cache keeps whatever the tier holds",
                        Bytes(bytes),
                        self.places
                    ),
                    (bytes, false) => format!(
                        ", and {} for {} checkpoint places as the devices lock them (one for \
                         each request that can run at once and two more; a chunk of places where \
                         places are small), which the cache keeps whatever the tier holds",
                        Bytes(bytes),
                        self.places
                    ),
                },
            ),
        };
        crate::progress::fact("RAM", format_args!("at most {} for the engine", Bytes(self.ram)));
        tracing::info!(
            event = "load_ram",
            ram_bytes = self.ram,
            step_buffer_bytes = self.step_buffers(),
            table_bytes = self.table,
            tower_bytes = self.tower,
            rest_bytes = self.lockable() - self.required,
            rest_for = match self.rest {
                Rest::Cache => "prompt_cache",
                Rest::Experts => "experts",
            },
            checkpoint_bytes = self.checkpoint,
            floor_bytes = self.floor,
            transit_bytes = self.transit,
            "{said}"
        );
    }
}

/// The most host RAM the engine may use: what the operator named, or all the
/// machine has (the limit of the process's control group where that is lower:
/// [`Meminfo::total`]). Below that limit the engine follows the machine
/// ([`Machine`]): its elastic memory is what is available less a headroom.
/// `needs` is what the engine must page-lock to run at all (its step buffers,
/// and what else a model or the prompt cache cannot do without), by what it
/// is for: a limit below their sum is refused, and the refusal names every
/// share. `nothing` says what is not spared when the machine reports no
/// memory.
fn ram_limit_of(
    options: &LoadOptions,
    site: &Site,
    needs: &[(&str, u64)],
    nothing: &str,
) -> Result<(u64, String), LoadError> {
    let required: u64 = needs.iter().map(|(_, bytes)| bytes).sum();
    let machine = machine();
    // What the engine really holds below its limit, as it stands now.
    let follows = match machine.available() {
        Some(available) => format!(
            "below it the engine holds what the machine has available, {} now, less a headroom \
             of {}, and gives memory back when other programs need it",
            Bytes(available),
            Bytes(machine.headroom())
        ),
        None => "the machine does not report what it has available, so the engine holds no \
                 more than it needs to run"
            .to_owned(),
    };
    let (ram, why_ram) = match options.ram {
        Some(ram) if site.shared.is_some() => (
            ram,
            format!(
                "{} of the server's limit (what the parts that models name leave), shared \
                 with the loaded models that name no part of their own: the engines hold no \
                 more than it together, and {} of it is left beside what the others lock to \
                 run; {follows}",
                Bytes(site.shared.unwrap_or(ram)),
                Bytes(ram)
            ),
        ),
        Some(ram) if site.ram_is_rest => {
            (ram, format!("what the server's limit has left next to the loaded models; {follows}"))
        }
        Some(ram) => (ram, format!("as asked; {follows}")),
        None => match Meminfo::total() {
            Some(total) => (
                total.max(required),
                match Meminfo::group_limit() {
                    Some(limit) if limit <= total => format!(
                        "the memory limit of the control group the server runs in ({} of \
                         memory.max or memory.high, below what the machine has); {follows}; \
                         --ram sets a lower limit",
                        Bytes(limit)
                    ),
                    _ => format!("all the machine has; {follows}; --ram sets a lower limit"),
                },
            ),
            None => (
                required,
                format!("the machine reports no memory, so {nothing}; --ram sets the limit"),
            ),
        },
    };
    if ram < required {
        let error = refuse(plan::too_little_ram(ram, needs));
        // What is left of the server's limit grows when a model is unloaded;
        // a number the operator named for this model does not.
        return Err(if site.ram_is_rest { short(site, error) } else { error });
    }
    Ok((ram, why_ram))
}

#[cfg(test)]
mod tests {
    use ares_vulkan::HeapState;

    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    /// The tester's RX 9070 XT (RADV, driver 3) on a machine of 64 GB (#346): heap 0, the GTT,
    /// 31.35 GiB, of which the process holds 40 MiB; with what the loaded models booked of it
    /// (`others`).
    fn gtt(others: u64) -> HeapCap {
        let size = (31.35 * GIB as f64) as u64;
        let heap = HeapState {
            index: 0,
            size,
            budget: Some(size),
            usage: Some(40 * MIB),
            device_local: false,
        };
        HeapCap::of((0, 3), heap, others)
    }

    /// A budget that may page-lock `lockable`, of which the engine needs `required` to run, with
    /// a floor of checkpoints and buffers in transit to the SSD.
    fn budget(lockable: u64, required: u64) -> Budget {
        let transit = 512 * MIB;
        Budget {
            ram: lockable + transit,
            visible: None,
            why: "what the machine has".to_owned(),
            required,
            table: 0,
            tower: 0,
            checkpoint: 64 * MIB,
            places: 4,
            floor: 256 * MIB,
            transit,
            ssd: None,
            durable: true,
            rest: Rest::Experts,
        }
    }

    fn site(beside: bool) -> Site {
        Site { beside, ram: None, named_ram: None, ram_is_rest: false, shared: None }
    }

    /// A program that reads the JSON log takes the plan's RAM from fields, not from the sentence
    /// (#310).
    #[test]
    fn the_plans_line_of_the_ram_has_its_figures_as_fields() {
        let plan = Budget { table: 128 * MIB, tower: 96 * MIB, ..budget(16 * GIB, 2 * GIB) };
        let lines = crate::load::json_lines(|| plan.log());
        let [line] = lines.as_slice() else { panic!("{lines:?}") };
        let fields = &line["fields"];
        assert_eq!(fields["event"], "load_ram");
        assert_eq!(fields["ram_bytes"], 16 * GIB + 512 * MIB);
        assert_eq!(fields["step_buffer_bytes"], 2 * GIB - (128 + 96) * MIB);
        assert_eq!(fields["table_bytes"], 128 * MIB);
        assert_eq!(fields["tower_bytes"], 96 * MIB);
        assert_eq!(fields["rest_bytes"], 14 * GIB);
        assert_eq!(fields["rest_for"], "experts");
        assert_eq!(fields["checkpoint_bytes"], 64 * MIB);
        assert_eq!(fields["floor_bytes"], 256 * MIB);
        assert_eq!(fields["transit_bytes"], 512 * MIB);
        let message = fields["message"].as_str().unwrap();
        assert!(message.starts_with("plan: RAM, at most 16.50 GiB for the engine"), "{message}");
        // A model without experts leaves the rest to the prompt cache.
        let cache = Budget { rest: Rest::Cache, ..budget(16 * GIB, 2 * GIB) };
        let lines = crate::load::json_lines(|| cache.log());
        assert_eq!(lines[0]["fields"]["rest_for"], "prompt_cache");
    }

    /// #568: the limit of a mixture is not cut. What it page-locks is, and the prompt cache with
    /// it; the tier of experts goes on in ordinary RAM.
    #[test]
    fn a_mixture_keeps_its_limit_past_the_heap() {
        let cap = gtt(0);
        let mut plan = budget(60 * GIB, 2 * GIB);
        let lines = crate::load::json_lines(|| {
            plan.cut_to(&cap, &site(false), true).unwrap();
            plan.log();
        });
        assert_eq!((plan.lockable(), plan.ram), (60 * GIB, 60 * GIB + plan.transit));
        assert_eq!((plan.visible(), plan.page_locked()), (Some(cap.cap), cap.cap));
        assert_eq!(plan.cache_ram(), cap.cap - 2 * GIB);
        let said = |line: usize| lines[line]["fields"]["message"].as_str().unwrap();
        assert!(said(0).contains("23.47 GiB at most are page-locked"), "{}", said(0));
        assert!(said(0).contains("lies in ordinary RAM"), "{}", said(0));
        assert!(said(1).contains("at most 23.47 GiB of it page-locked"), "{}", said(1));
        // Within the cap nothing is said of ordinary RAM.
        let mut within = budget(16 * GIB, 2 * GIB);
        within.cut_to(&cap, &site(false), true).unwrap();
        assert_eq!((within.visible(), within.page_locked()), (None, 16 * GIB));
    }

    #[test]
    fn the_testers_plan_of_33_gib_is_cut_to_the_heap() {
        // No --ram: the plan took what the machine had. A model without experts locks all it
        // holds.
        let cap = gtt(0);
        let mut plan = Budget { rest: Rest::Cache, ..budget((33.4 * GIB as f64) as u64, 2 * GIB) };
        plan.cut_to(&cap, &site(false), false).unwrap();
        // What the engine page-locks (the runtime's limit) is the cap; the buffers in transit
        // are ordinary memory on top of it.
        assert_eq!(Bytes(plan.lockable()).to_string(), "23.47 GiB");
        assert_eq!(plan.lockable(), cap.cap);
        assert_eq!(plan.ram, cap.cap + plan.transit);
        assert_eq!(plan.cache_ram(), cap.cap - 2 * GIB);
        assert!(plan.why.ends_with("; cut to the devices' host heap"), "{}", plan.why);
        // A plan within the cap stays as it is.
        let mut within = budget(16 * GIB, 2 * GIB);
        within.cut_to(&cap, &site(false), true).unwrap();
        assert_eq!((within.lockable(), within.why.as_str()), (16 * GIB, "what the machine has"));
    }

    /// On a pool the ordinary memory in transit is the same RAM, so the cap covers it; on a heap
    /// of its own it comes on top of the page-locked cap.
    #[test]
    fn a_pool_cap_holds_the_buffers_in_transit_too() {
        let mut cap = gtt(0);
        cap.pool = Some((0, crate::load::pool::Pool { bytes: 52 * GIB, host: 13 * GIB }));
        let mut plan = budget(30 * GIB, 2 * GIB);
        plan.cut_to(&cap, &site(false), false).unwrap();
        assert_eq!(plan.ram, cap.cap);
        assert_eq!((plan.visible(), plan.page_locked()), (None, cap.cap - plan.transit));
        let mut off = Budget { rest: Rest::Cache, ..budget(30 * GIB, 2 * GIB) };
        let heap = gtt(0);
        off.cut_to(&heap, &site(false), false).unwrap();
        assert_eq!(off.ram, heap.cap + off.transit);
    }

    /// #568 beside #207: the tier of a mixture goes on in ordinary RAM past a heap of the card's
    /// own, and never past a pool, whose memory the plan has given the device already.
    #[test]
    fn a_mixture_has_no_ordinary_ram_past_a_pool() {
        let own = gtt(0);
        let pool = crate::load::pool::Pool { bytes: 52 * GIB, host: 13 * GIB };
        // Also where the cap is that of a card's own heap beside the pool.
        for beside in [u64::MAX, own.cap] {
            let cap = HeapCap { pool: Some((0, pool)), beside, ..own };
            let mut plan = Budget { transit: 0, ram: 60 * GIB, ..budget(60 * GIB, 2 * GIB) };
            plan.cut_to(&cap, &site(false), true).unwrap();
            assert_eq!((plan.visible(), plan.lockable()), (None, cap.cap));
            assert_eq!((plan.ram, plan.page_locked()), (cap.cap, cap.cap));
        }
        let mut plan = budget(60 * GIB, 2 * GIB);
        plan.cut_to(&own, &site(false), true).unwrap();
        assert_eq!((plan.visible(), plan.lockable()), (Some(own.cap), 60 * GIB));
    }

    /// A context plan on a pool reserves the checkpoints in transit to the drive as well; without
    /// a drive, and on a heap of its own, only the floor places.
    #[test]
    fn a_pool_keeps_the_checkpoints_in_transit_out_of_the_context() {
        let pool = HeapCap {
            pool: Some((0, crate::load::pool::Pool { bytes: 52 * GIB, host: 13 * GIB })),
            ..gtt(0)
        };
        let own = gtt(0);
        let checkpoint = 64 * MIB;
        let parallel = 2;
        let floor = |drive| u64::from(ares_runtime::floor_places(parallel, drive)) * checkpoint;
        // Three floor places with a drive, and the three in transit.
        assert_eq!(floor(true), 3 * checkpoint);
        assert_eq!(
            checkpoints_kept(checkpoint, parallel, true, Some(&pool)),
            floor(true) + 3 * checkpoint
        );
        assert_eq!(checkpoints_kept(checkpoint, parallel, false, Some(&pool)), floor(false));
        assert_eq!(checkpoints_kept(checkpoint, parallel, true, Some(&own)), floor(true));
        assert_eq!(checkpoints_kept(checkpoint, parallel, true, None), floor(true));
    }

    #[test]
    fn a_cap_below_what_the_engine_needs_to_run_is_refused() {
        let cap = gtt(0);
        // What it needs beside the buffers in transit takes the cap exactly: it loads.
        let mut exact = budget(30 * GIB, cap.cap - 256 * MIB);
        exact.cut_to(&cap, &site(false), true).unwrap();
        assert_eq!(exact.cache_ram(), 256 * MIB);
        // A byte more is refused, naming the heap.
        let mut over = budget(30 * GIB, cap.cap - 256 * MIB + 1);
        let refused = over.cut_to(&cap, &site(false), true).unwrap_err();
        assert!(matches!(refused, LoadError::Options(_)), "{refused:?}");
        assert!(refused.to_string().contains("heap 0, 31.35 GiB"), "{refused}");
        // Beside other models, whose bookings left 3.51 GiB, it is no room: unloading them
        // frees the heap.
        let crowded = gtt(20 * GIB);
        let refused = budget(30 * GIB, 4 * GIB).cut_to(&crowded, &site(true), false).unwrap_err();
        assert!(matches!(refused, LoadError::NoRoom(_)), "{refused:?}");
        assert!(refused.to_string().contains("may page-lock 20.00 GiB"), "{refused}");
    }

    #[test]
    fn a_limit_the_heap_cut_says_so() {
        let cap = gtt(0);
        assert_eq!(
            cut_lockable((60 * GIB, RamFrom::Machine), Some(&cap)),
            (cap.cap, RamFrom::Heap)
        );
        assert_eq!(cut_lockable((26 * GIB, RamFrom::Named), Some(&cap)), (cap.cap, RamFrom::Heap));
        assert_eq!(
            cut_lockable((16 * GIB, RamFrom::Named), Some(&cap)),
            (16 * GIB, RamFrom::Named)
        );
        assert_eq!(cut_lockable((60 * GIB, RamFrom::Machine), None), (60 * GIB, RamFrom::Machine));
    }
}
