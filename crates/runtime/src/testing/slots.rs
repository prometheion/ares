//! Expert slots in ordinary memory, for tests of the expert store without a
//! device.

use std::collections::VecDeque;
use std::time::Duration;

use ares_cuda::FarExpert;

use super::CappedLocker;
use crate::expert_store::{SlotDevice, StoreError};

enum HostOp {
    Upload {
        pool: usize,
        at: usize,
        src: *const u8,
        len: usize,
    },
    Download {
        pool: usize,
        at: usize,
        dst: *mut u8,
        len: usize,
    },
    Copy {
        from_pool: usize,
        from: usize,
        pool: usize,
        at: usize,
        len: usize,
    },
    Entry {
        layer: usize,
        expert: u32,
        slot: i32,
    },
    Claim {
        layer: usize,
        token: u32,
        groups: Vec<u32>,
    },
    Deliver {
        layer: usize,
        token: u32,
        sums: Vec<f32>,
    },
    /// Records of the tables of experts in RAM: (layer, expert, record).
    Far(Vec<(usize, u32, FarExpert)>),
    /// Of one stream: wait until the other has run up to this one.
    Barrier(u64),
}

/// What the mock device has of a layer's host share.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostShareState {
    /// The claims of the latest record: its token and the claimed groups.
    pub claimed: Option<(u32, Vec<u32>)>,
    /// The sums that were delivered last, and for which token.
    pub delivered: Option<(u32, Vec<f32>)>,
}

/// Expert slots in ordinary memory: a [`SlotDevice`] without a device, for
/// tests of the store. What is enqueued runs only when [`HostSlots::run`]
/// says so, as a device runs it some time later.
pub struct HostSlots {
    pools: Vec<(Vec<u8>, u64)>,
    /// The bytes of a piece of a pool's memory (0: the memory stays), per
    /// pool and piece whether memory is behind it, and how many pieces more
    /// the device has room to take (`None`: any).
    piece: u64,
    mapped: Vec<Vec<bool>>,
    room: Option<usize>,
    tables: Vec<Vec<i32>>,
    shares: Vec<HostShareState>,
    queue: VecDeque<(u64, HostOp)>,
    enqueued: u64,
    done: u64,
    /// With [`HostSlots::lagging`]: the copies out of slots (the copies down
    /// and the moves with their entries) on a stream of their own, which runs
    /// only when the uploads have nothing left or wait for it, as a device's
    /// two streams may; what has run of it.
    lag: bool,
    /// With [`HostSlots::overtaking`]: that stream runs first, wherever it does not wait.
    ahead: bool,
    down: VecDeque<(u64, HostOp)>,
    done_down: u64,
    /// What a step waits for ([`HostSlots::fence`]): the last removal, or wait for the moves.
    fence: u64,
    /// The tables of experts in RAM as the device has them ([`HostSlots::reading_in_ram`]), and
    /// as the host wrote them for the next flush.
    far: Option<Vec<Vec<FarExpert>>>,
    far_mirror: Vec<Vec<FarExpert>>,
    far_dirty: Vec<(usize, u32)>,
    /// The bytes a second of the link by the device's clock, and the bytes that were uploaded
    /// since the store last asked.
    link: f64,
    uploaded: u64,
    /// Whose pieces of ordinary memory the device does not reach.
    reach: Option<CappedLocker>,
}

impl std::fmt::Debug for HostSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HostSlots({} pools, {} waiting)", self.pools.len(), self.queue.len())
    }
}

impl HostSlots {
    /// Pools of `(slot bytes, slots)` and empty tables for `n_layers` layers
    /// of `n_experts` experts.
    pub fn new(pools: &[(u64, u32)], n_layers: usize, n_experts: u32) -> Self {
        Self {
            pools: pools
                .iter()
                .map(|(stride, slots)| (vec![0; (*stride * u64::from(*slots)) as usize], *stride))
                .collect(),
            piece: 0,
            mapped: vec![Vec::new(); pools.len()],
            room: None,
            tables: vec![vec![-1; n_experts as usize]; n_layers],
            shares: vec![HostShareState::default(); n_layers],
            queue: VecDeque::new(),
            enqueued: 0,
            done: 0,
            lag: false,
            ahead: false,
            down: VecDeque::new(),
            done_down: 0,
            fence: 0,
            far: None,
            far_mirror: Vec::new(),
            far_dirty: Vec::new(),
            link: 1e9,
            uploaded: 0,
            reach: None,
        }
    }

    /// The same, with kernels that read the experts of the RAM tier where they lie: tables
    /// of experts in RAM for every layer.
    pub fn reading_in_ram(mut self) -> Self {
        let tables = vec![vec![FarExpert::default(); self.tables[0].len()]; self.tables.len()];
        self.far = Some(tables.clone());
        self.far_mirror = tables;
        self
    }

    /// The device reaches no ordinary memory of `locker`: a copy from or to it fails the test.
    pub fn reaches(&mut self, locker: &CappedLocker) {
        self.reach = Some(locker.clone());
    }

    fn assert_reaches(&self, at: *const u8, len: usize) {
        if let Some(locker) = &self.reach {
            assert!(!locker.is_ordinary(at, len), "the device was given ordinary memory");
        }
    }

    /// The link brings `per_second` bytes a second by the device's clock
    /// ([`SlotDevice::uploaded`]), whenever the host runs its copies (1 GB/s at first).
    pub fn set_link(&mut self, per_second: f64) {
        self.link = per_second;
    }

    /// The record of `expert` of `layer` in the tables of experts in RAM as the device has it
    /// now: `None` where the device reads none there or the record is not published.
    pub fn far_record(&self, layer: usize, expert: u32) -> Option<FarExpert> {
        let record = self.far.as_ref()?[layer][expert as usize];
        (record.gate != 0).then_some(record)
    }

    /// The same, with the copies out of slots on a stream of their own that
    /// runs behind the uploads and table entries, wherever nothing orders the
    /// two: the order a device's two streams do not promise.
    pub fn lagging(mut self) -> Self {
        self.lag = true;
        self
    }

    /// From now on the copies out of slots are on a stream of their own that runs ahead of the
    /// uploads and table entries, wherever nothing orders the two: the other order a device's two
    /// streams may take. Nothing may wait when it is called.
    pub fn overtaking(&mut self) {
        assert_eq!(self.waiting(), 0, "the device has work of one stream");
        (self.lag, self.ahead) = (true, true);
        self.done_down = self.done;
    }

    /// The same, with the memory of every pool in pieces of `piece` bytes
    /// that the store gives back and takes again.
    pub fn with_pieces(mut self, piece: u64) -> Self {
        self.piece = piece;
        self.mapped = self
            .pools
            .iter()
            .map(|(bytes, _)| vec![true; (bytes.len() as u64).div_ceil(piece) as usize])
            .collect();
        self
    }

    /// The same, with the lowest `without` pieces of every pool without memory at the start,
    /// as a pool starts that grows into memory another model's tier gives up later.
    pub fn starting_without(mut self, without: usize) -> Self {
        for mapped in &mut self.mapped {
            let n = without.min(mapped.len());
            mapped[..n].fill(false);
        }
        self
    }

    /// Whether piece `piece` of pool `pool` has memory behind it.
    pub fn is_mapped(&self, pool: usize, piece: usize) -> bool {
        self.mapped[pool].get(piece).copied().unwrap_or(self.piece == 0)
    }

    /// The device has room to take `pieces` pieces more (`None`: any).
    pub fn set_room(&mut self, pieces: Option<usize>) {
        self.room = pieces;
    }

    /// Panics when `len` bytes at `at` of pool `pool` lie in a piece without
    /// memory: what a device would fault on.
    fn check_mapped(&self, pool: usize, at: usize, len: usize) {
        if self.piece == 0 || len == 0 {
            return;
        }
        let (first, last) = (at as u64 / self.piece, (at + len - 1) as u64 / self.piece);
        for k in first..=last {
            assert!(
                self.mapped[pool][k as usize],
                "pool {pool}: bytes {at}+{len} in piece {k}, which has no memory"
            );
        }
    }

    /// Runs up to `n` of the enqueued operations, in order; returns how many ran.
    pub fn run(&mut self, n: usize) -> usize {
        let mut ran = 0;
        while ran < n {
            // The uploads first, as far as no barrier holds them, then the copies out of slots; or
            // the other way round.
            let ready = |queue: &VecDeque<(u64, HostOp)>, other: u64| match queue.front() {
                Some((_, HostOp::Barrier(id))) => *id <= other,
                front => front.is_some(),
            };
            let (up, down) = (ready(&self.queue, self.done_down), ready(&self.down, self.done));
            let from_down = if self.ahead { down || !up } else { !up };
            let first = if from_down { self.down.pop_front() } else { self.queue.pop_front() };
            let (from_down, (id, op)) = match first {
                Some(op) => (from_down, op),
                None => match self.queue.pop_front() {
                    Some(op) => (false, op),
                    None => break,
                },
            };
            match &op {
                HostOp::Upload { pool, at, len, .. } | HostOp::Download { pool, at, len, .. } => {
                    self.check_mapped(*pool, *at, *len);
                }
                HostOp::Copy { from_pool, from, pool, at, len } => {
                    self.check_mapped(*from_pool, *from, *len);
                    self.check_mapped(*pool, *at, *len);
                }
                _ => {}
            }
            match op {
                HostOp::Upload { pool, at, src, len } => {
                    // SAFETY: `upload`'s caller keeps the source valid until
                    // a later mark is passed, which needs this to have run.
                    let src = unsafe { std::slice::from_raw_parts(src, len) };
                    self.pools[pool].0[at..at + len].copy_from_slice(src);
                    self.uploaded += len as u64;
                }
                HostOp::Download { pool, at, dst, len } => {
                    // SAFETY: as above, for `download`'s destination.
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst, len) };
                    dst.copy_from_slice(&self.pools[pool].0[at..at + len]);
                }
                HostOp::Copy { from_pool, from, pool, at, len } => {
                    let bytes = self.pools[from_pool].0[from..from + len].to_vec();
                    self.pools[pool].0[at..at + len].copy_from_slice(&bytes);
                }
                HostOp::Entry { layer, expert, slot } => self.tables[layer][expert as usize] = slot,
                HostOp::Claim { layer, token, groups } => {
                    self.shares[layer].claimed = Some((token, groups));
                }
                HostOp::Deliver { layer, token, sums } => {
                    self.shares[layer].delivered = Some((token, sums));
                }
                HostOp::Far(records) => {
                    let tables = self.far.as_mut().expect("tables of experts in RAM");
                    for (layer, expert, record) in records {
                        tables[layer][expert as usize] = record;
                    }
                }
                HostOp::Barrier(_) => {}
            }
            if from_down {
                self.done_down = id;
            } else {
                self.done = id;
            }
            ran += 1;
        }
        ran
    }

    /// Runs what the stream of a step waits for before its first kernel, as
    /// [`Slots::fence`](crate::expert_store::Slots::fence) has it wait, and no more.
    pub fn fence(&mut self) {
        while self.done < self.fence && self.run(1) > 0 {}
    }

    /// The table entry of an expert as the device has it now.
    pub fn entry(&self, layer: usize, expert: u32) -> i32 {
        self.tables[layer][expert as usize]
    }

    /// The host share of a layer as the device has it now.
    pub fn share(&self, layer: usize) -> &HostShareState {
        &self.shares[layer]
    }

    /// The bytes of a slot as the device has them now.
    pub fn slot(&self, pool: usize, slot: u32) -> &[u8] {
        let (bytes, stride) = &self.pools[pool];
        &bytes[(u64::from(slot) * stride) as usize..][..*stride as usize]
    }

    /// How many operations wait.
    pub fn waiting(&self) -> usize {
        self.queue.len() + self.down.len()
    }

    fn push(&mut self, op: HostOp) {
        self.enqueued += 1;
        self.queue.push_back((self.enqueued, op));
    }

    /// A copy out of slots: on the stream of its own when it lags.
    fn push_down(&mut self, op: HostOp) {
        if !self.lag {
            return self.push(op);
        }
        self.enqueued += 1;
        self.down.push_back((self.enqueued, op));
    }

    /// The last copy out of slots that touches `len` bytes at `at` of `pool`.
    fn down_touching(&self, pool: usize, at: usize, len: usize) -> Option<u64> {
        self.down
            .iter()
            .rev()
            .find(|(_, op)| match op {
                HostOp::Download { pool: p, at: a, len: l, .. } => {
                    *p == pool && *a < at + len && a + l > at
                }
                HostOp::Copy { pool: p, at: a, len: l, from_pool, from, .. } => {
                    (*p == pool && *a < at + len && a + l > at)
                        || (*from_pool == pool && *from < at + len && from + l > at)
                }
                _ => false,
            })
            .map(|(id, _)| *id)
    }
}

impl SlotDevice for HostSlots {
    unsafe fn upload(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<(), StoreError> {
        self.assert_reaches(src, len);
        let at = (u64::from(slot) * self.pools[pool].1 + offset) as usize;
        // An upload into a slot whose old bytes are still on their way out
        // waits for that copy, as on a device.
        if let Some(id) = self.down_touching(pool, at, len) {
            self.push(HostOp::Barrier(id));
        }
        self.push(HostOp::Upload { pool, at, src, len });
        Ok(())
    }

    unsafe fn download(
        &mut self,
        pool: usize,
        slot: u32,
        offset: u64,
        dst: *mut u8,
        len: usize,
    ) -> Result<(), StoreError> {
        self.assert_reaches(dst, len);
        let at = (u64::from(slot) * self.pools[pool].1 + offset) as usize;
        self.push_down(HostOp::Download { pool, at, dst, len });
        Ok(())
    }

    fn adopt(
        &mut self,
        from_pool: usize,
        from: u32,
        pool: usize,
        slot: u32,
        parts: &[(u64, usize)],
        layer: usize,
        expert: u32,
    ) -> Result<(), StoreError> {
        for (offset, len) in parts {
            let from = (u64::from(from) * self.pools[from_pool].1 + offset) as usize;
            let at = (u64::from(slot) * self.pools[pool].1 + offset) as usize;
            self.push_down(HostOp::Copy { from_pool, from, pool, at, len: *len });
        }
        self.push_down(HostOp::Entry { layer, expert, slot: slot as i32 });
        Ok(())
    }

    fn set_entry(&mut self, layer: usize, expert: u32, slot: i32) -> Result<(), StoreError> {
        self.push(HostOp::Entry { layer, expert, slot });
        if slot < 0 {
            self.fence = self.enqueued;
        }
        Ok(())
    }

    fn publish(
        &mut self,
        layer: usize,
        expert: u32,
        record: FarExpert,
        now: bool,
    ) -> Result<(), StoreError> {
        if self.far.is_none() {
            return Err(StoreError::Plan("the device reads no experts in RAM".into()));
        }
        assert_ne!(record.gate, 0, "a record is published with its addresses");
        self.far_mirror[layer][expert as usize] = record;
        if now {
            self.push(HostOp::Far(vec![(layer, expert, record)]));
        } else {
            self.far_dirty.push((layer, expert));
        }
        Ok(())
    }

    fn withdraw(&mut self, layer: usize, expert: u32) -> Result<(), StoreError> {
        assert!(self.far.is_some(), "a record withdrawn on a device that reads none in RAM");
        self.far_mirror[layer][expert as usize] = FarExpert::default();
        self.far_dirty.push((layer, expert));
        Ok(())
    }

    fn flush_far(&mut self) -> Result<(), StoreError> {
        let dirty = std::mem::take(&mut self.far_dirty);
        if !dirty.is_empty() {
            let records =
                dirty.into_iter().map(|(l, e)| (l, e, self.far_mirror[l][e as usize])).collect();
            self.push(HostOp::Far(records));
        }
        Ok(())
    }

    fn mark(&mut self, down: bool) -> Result<u64, StoreError> {
        if !self.lag {
            return Ok(self.enqueued);
        }
        // The last op of the stream, and which stream it is (the lowest bit).
        let last =
            |queue: &VecDeque<(u64, HostOp)>, done: u64| queue.back().map_or(done, |op| op.0);
        Ok(match down {
            true => last(&self.down, self.done_down) * 2 + 1,
            false => last(&self.queue, self.done) * 2,
        })
    }

    fn passed(&mut self, mark: u64) -> Result<bool, StoreError> {
        if !self.lag {
            return Ok(mark <= self.done);
        }
        Ok(match mark & 1 {
            1 => mark / 2 <= self.done_down || self.down.front().is_none_or(|op| op.0 > mark / 2),
            _ => mark / 2 <= self.done || self.queue.front().is_none_or(|op| op.0 > mark / 2),
        })
    }

    fn uploaded(&mut self) -> Result<Option<(Duration, u64)>, StoreError> {
        let bytes = std::mem::take(&mut self.uploaded);
        Ok((bytes > 0).then(|| (Duration::from_secs_f64(bytes as f64 / self.link), bytes)))
    }

    fn order(&mut self) -> Result<(), StoreError> {
        if let Some((id, _)) = self.down.back() {
            let id = *id;
            self.push(HostOp::Barrier(id));
            self.fence = self.enqueued;
        }
        Ok(())
    }

    fn order_moves(&mut self) -> Result<(), StoreError> {
        if let Some((id, _)) = self.queue.back().filter(|_| self.lag) {
            let id = *id;
            self.push_down(HostOp::Barrier(id));
        }
        Ok(())
    }

    fn claim(&mut self, layer: usize, token: u32, groups: &[u32]) -> Result<(), StoreError> {
        self.push(HostOp::Claim { layer, token, groups: groups.to_vec() });
        Ok(())
    }

    fn deliver(&mut self, layer: usize, token: u32, sums: &[f32]) -> Result<(), StoreError> {
        self.push(HostOp::Deliver { layer, token, sums: sums.to_vec() });
        Ok(())
    }

    fn pieces(&self, pool: usize) -> (u64, usize) {
        if self.piece == 0 { (0, 0) } else { (self.piece, self.mapped[pool].len()) }
    }

    fn give_piece(&mut self, pool: usize, piece: usize) {
        // Nothing that was enqueued may still touch it.
        let (start, end) = (piece as u64 * self.piece, (piece as u64 + 1) * self.piece);
        for (_, op) in self.queue.iter().chain(&self.down) {
            let touches = |p: usize, at: usize, len: usize| {
                p == pool && (at as u64) < end && (at + len) as u64 > start
            };
            let busy = match op {
                HostOp::Upload { pool, at, len, .. } | HostOp::Download { pool, at, len, .. } => {
                    touches(*pool, *at, *len)
                }
                HostOp::Copy { from_pool, from, pool, at, len } => {
                    touches(*from_pool, *from, *len) || touches(*pool, *at, *len)
                }
                _ => false,
            };
            assert!(!busy, "piece {piece} of pool {pool} is given back while a copy touches it");
        }
        self.mapped[pool][piece] = false;
    }

    fn take_piece(&mut self, pool: usize, piece: usize) -> Result<bool, StoreError> {
        match &mut self.room {
            Some(0) => return Ok(false),
            Some(room) => *room -= 1,
            None => {}
        }
        self.mapped[pool][piece] = true;
        Ok(true)
    }

    fn piece_mapped(&self, pool: usize, piece: usize) -> bool {
        self.is_mapped(pool, piece)
    }
}
