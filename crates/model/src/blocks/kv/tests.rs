//! Tests of the exact pool and the group's table on a device: sequences go
//! through the page pool, the kernels write their rows, and what is stored is
//! compared with what `ares_quant::KvHead` stores for the same rows.
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test --release -p ares-model --lib kv:: -- --test-threads=1
//! ```

use std::sync::OnceLock;

use ares_core::Ledger;
use ares_cuda::{
    AttendBuffers, AttentionKernels, AttnRow, CacheFormat, CacheGeometry, Device, DeviceBuffer,
    DevicePtr, PlanConfig, Planner, Stream, Wait, device_count,
};
use ares_quant::{KvFormat, KvHead, KvPolicy};
use ares_state::{PagePool, Sequence};

use super::super::PAGE_ENTRY;
use super::super::forms::Reach;
use super::{Group, Layer, writing_rows};

const TILE: usize = 128;

fn gpus() -> Option<&'static [Device]> {
    static DEVICES: OnceLock<Option<Vec<Device>>> = OnceLock::new();
    DEVICES
        .get_or_init(|| {
            if std::env::var_os("ARES_TEST_CUDA").is_none() {
                eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
                return None;
            }
            let count = device_count().expect("the CUDA driver");
            assert!(count > 0, "ARES_TEST_CUDA is set but the driver reports no device");
            Some((0..count).map(|i| Device::open(i, Wait::Block).expect("open device")).collect())
        })
        .as_deref()
}

/// A deterministic generator, so failures reproduce.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn gaussian(&mut self) -> f32 {
        let unit = |r: &mut Rng| ((r.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
        let u1 = (unit(self) + 1.0) * 0.5 + 1e-7;
        let u2 = unit(self);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::PI * u2).cos()
    }
}

fn cache_format(f: KvFormat) -> CacheFormat {
    CacheFormat::ALL[KvFormat::ALL.iter().position(|x| *x == f).unwrap()]
}

fn download(buffer: &DeviceBuffer) -> Vec<u8> {
    let mut out = vec![0u8; buffer.len() as usize];
    buffer.read(0, &mut out).unwrap();
    out
}

fn bytes_of<T: Copy>(values: &[T], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    values.iter().flat_map(|v| f(*v)).collect()
}

fn upload(device: &Device, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, bytes.len().max(16) as u64).unwrap();
    buffer.write(0, bytes).unwrap();
    buffer
}

fn zeroed(device: &Device, len: u64) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, len.max(16)).unwrap();
    buffer.write(0, &vec![0u8; len.max(16) as usize]).unwrap();
    buffer
}

/// The rows of the cell whose text up to it hashes to `path`: K and V of every
/// KV head, `[head][D]`.
fn cell_rows(path: u64, heads: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(path | 1);
    for _ in 0..4 {
        rng.next();
    }
    let channel: Vec<f32> = (0..heads * d).map(|_| rng.gaussian()).collect();
    let row = |rng: &mut Rng| -> Vec<f32> {
        channel
            .iter()
            .map(|c| {
                let v = 0.5 * c + rng.gaussian();
                if rng.next().is_multiple_of(300) { v * 12.0 } else { v }
            })
            .collect()
    };
    (row(&mut rng), row(&mut rng))
}

fn mix(path: u64, token: u32) -> u64 {
    let mut h = path ^ (u64::from(token) + 0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// One sequence in a slot: its pages and the hash of the text up to each cell.
struct Seq {
    slot: u32,
    cells: Sequence,
    path: Vec<u64>,
    /// The reference, for a sequence that does not share its pages.
    heads: Vec<KvHead>,
}

struct Rig<'a> {
    kernels: AttentionKernels,
    stream: Stream,
    geo: CacheGeometry,
    policy: KvPolicy,
    pages: Group,
    converted: DeviceBuffer,
    status: DeviceBuffer,
    pool: PagePool,
    page_tab: Vec<u32>,
    stride: u32,
    device: &'a Device,
}

impl<'a> Rig<'a> {
    fn new(
        device: &'a Device,
        k: KvFormat,
        v: KvFormat,
        d: u32,
        exact: u32,
        pages: u32,
        slots: u32,
    ) -> Self {
        Self::with_queries(device, k, v, d, 4, exact, pages, slots)
    }

    /// A rig whose KV heads have `q_per_kv` query heads each.
    #[allow(clippy::too_many_arguments)]
    fn with_queries(
        device: &'a Device,
        k: KvFormat,
        v: KvFormat,
        d: u32,
        q_per_kv: u32,
        exact: u32,
        pages: u32,
        slots: u32,
    ) -> Self {
        let geo = CacheGeometry {
            k: cache_format(k),
            v: cache_format(v),
            head_dim: d,
            kv_heads: 2,
            kv_total: 2,
            first_kv_head: 0,
            q_per_kv,
        };
        let policy = KvPolicy::new(k, v);
        let stride = 24;
        let mut ledger = Ledger::new("test", 1 << 34);
        let layers = vec![Layer { geo, pool: 0, exact: 0, window: None, ring: false }];
        let formats = (geo.k, geo.v);
        let group = Group::new(
            device,
            &mut ledger,
            "test",
            layers,
            formats,
            exact,
            pages,
            slots,
            stride,
            true,
            0,
        )
        .unwrap();
        assert_eq!(
            super::newest_cells(geo.k, geo.v),
            policy.exact_newest_cells as u32,
            "the group keeps the newest cells the policy keeps"
        );
        Self {
            kernels: AttentionKernels::load(device).unwrap(),
            stream: Stream::new(device, 0).unwrap(),
            geo,
            policy,
            pages: group,
            converted: zeroed(device, u64::from(pages) * geo.converted_entry_bytes()),
            status: zeroed(device, 4),
            pool: PagePool::new(pages, TILE as u32),
            page_tab: vec![0; (slots * stride) as usize],
            stride,
            device,
        }
    }

    fn seq(&self, slot: u32) -> Seq {
        let heads = (0..self.geo.kv_heads)
            .map(|_| KvHead::new(self.policy, self.geo.head_dim as usize).unwrap())
            .collect();
        Seq { slot, cells: Sequence::new(), path: Vec::new(), heads }
    }

    /// Tells the group what the pool freed since the last step.
    fn frees(&mut self) {
        let mut freed = Vec::new();
        self.pool.take_freed(1024, &mut freed);
        self.pages.release(freed);
    }

    /// Writes the conductor's page table for the pages `seq` has from `first`.
    fn tabulate(&mut self, seq: &Seq, first: usize) {
        for (i, page) in seq.cells.pages().iter().enumerate().skip(first) {
            self.page_tab[(seq.slot * self.stride) as usize + i] = page.0 | PAGE_ENTRY;
        }
    }

    /// One step of the sequences: `(sequence, tokens, a draft window?)`. Returns
    /// nothing; a draft window is settled with [`Rig::accept`].
    fn step(&mut self, ops: &mut [(&mut Seq, Vec<u32>, bool)]) {
        let mut reaches = Vec::new();
        let mut plan: Vec<(usize, usize)> = Vec::new();
        let mut rows = Vec::new();
        let (mut k_all, mut v_all) = (Vec::new(), Vec::new());
        let d = self.geo.head_dim as usize;
        let heads = self.geo.kv_heads as usize;
        for (seq, tokens, draft) in ops.iter_mut() {
            let first = seq.cells.len() as u32;
            let grown = seq.cells.append(&mut self.pool, tokens.len() as u64).unwrap();
            let dirty_from = grown.first_cell as usize / TILE;
            if let Some(copy) = grown.copy {
                self.frees();
                self.pages
                    .copy_page(
                        &self.kernels,
                        &self.stream,
                        self.converted.ptr(),
                        self.status.ptr(),
                        copy.from.0,
                        copy.to.0,
                    )
                    .unwrap();
            }
            self.tabulate(seq, dirty_from);
            for (i, token) in tokens.iter().enumerate() {
                let before = seq.path.last().copied().unwrap_or(0);
                let path = mix(before, *token);
                seq.path.push(path);
                let (k, v) = cell_rows(path, heads, d);
                for (h, head) in seq.heads.iter_mut().enumerate() {
                    if *draft {
                        head.append_pending(&k[h * d..(h + 1) * d], &v[h * d..(h + 1) * d])
                            .unwrap();
                    } else {
                        head.append(&k[h * d..(h + 1) * d], &v[h * d..(h + 1) * d]).unwrap();
                    }
                }
                k_all.extend(k);
                v_all.extend(v);
                rows.push(AttnRow {
                    table: seq.slot * self.stride,
                    pos: first + i as u32,
                    slot_base: 0,
                    n_slots: 0,
                });
            }
            reaches.push(Reach {
                slot: seq.slot,
                pos0: first,
                rows: tokens.len() as u32,
                writes: true,
                settles: !*draft,
            });
            plan.push((first as usize, tokens.len()));
        }
        self.frees();
        self.pages
            .prepare(
                Some(&self.kernels),
                &self.stream,
                &reaches,
                &self.page_tab,
                DevicePtr::NULL,
                self.converted.ptr(),
                self.status.ptr(),
                false,
            )
            .unwrap();
        let rows_dev = upload(self.device, &AttnRow::to_bytes(&rows));
        let k_dev = upload(self.device, &bytes_of(&k_all, f32::to_le_bytes));
        let v_dev = upload(self.device, &bytes_of(&v_all, f32::to_le_bytes));
        // SAFETY: the buffers have the sizes the geometry gives; the table has
        // the entries the rows name.
        unsafe {
            self.kernels
                .append(
                    &self.stream,
                    &self.geo,
                    rows_dev.ptr(),
                    rows.len() as u32,
                    k_dev.ptr(),
                    v_dev.ptr(),
                    self.pages.table(DevicePtr::NULL),
                    self.pages.exact(),
                    self.converted.ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    self.status.ptr(),
                )
                .unwrap();
        }
        self.stream.synchronize().unwrap();
    }

    /// Settles a draft window: the first `keep` of its rows are accepted.
    fn accept(&mut self, seq: &mut Seq, rows: usize, keep: usize) {
        let len = seq.cells.len() as usize - (rows - keep);
        seq.cells.truncate(&mut self.pool, len as u64);
        seq.path.truncate(len);
        for head in &mut seq.heads {
            head.truncate(len).unwrap();
            head.settle().unwrap();
        }
        self.pages.settled(seq.slot, len as u32, &self.page_tab);
    }

    /// The step a sequence would start with, which converts what left its
    /// window.
    fn flush(&mut self, seq: &Seq) {
        self.frees();
        let r = Reach {
            slot: seq.slot,
            pos0: seq.cells.len() as u32,
            rows: 0,
            writes: false,
            settles: false,
        };
        self.pages
            .prepare(
                Some(&self.kernels),
                &self.stream,
                &[r],
                &self.page_tab,
                DevicePtr::NULL,
                self.converted.ptr(),
                self.status.ptr(),
                false,
            )
            .unwrap();
        self.stream.synchronize().unwrap();
    }

    /// The entry of tile `tile` of `seq` as the group's table names it.
    fn entry(&self, seq: &Seq, tile: usize) -> u32 {
        self.pages.entries(&self.page_tab)[(seq.slot * self.stride) as usize + tile]
    }

    /// Checks that every stored cell of `seq` is what its form should hold for
    /// the rows of its text: exact cells as f16, converted tiles as `encode_tile`
    /// writes them. With `policy`, also that the forms are those the policy asks
    /// for (a sequence that shares nothing).
    fn check(&self, seq: &Seq, policy: bool, label: &str) {
        let geo = self.geo;
        let (d, heads) = (geo.head_dim as usize, geo.kv_heads as usize);
        let exact = self.pages.exact_buffer().map(download).unwrap_or_default();
        let converted = download(&self.converted);
        let (ee, ce) = (geo.exact_entry_bytes() as usize, geo.converted_entry_bytes() as usize);
        let ch = geo.converted_head_bytes() as usize;
        let (rbk, rbv) =
            (geo.k.row_bytes(geo.head_dim) as usize, geo.v.row_bytes(geo.head_dim) as usize);
        let (km, vm) =
            (geo.k.mean_bytes(geo.head_dim) as usize, geo.v.mean_bytes(geo.head_dim) as usize);
        let len = seq.cells.len() as usize;
        if policy {
            let range = self.policy.quantized_cells(len);
            for tile in 0..len.div_ceil(TILE) {
                let converted = self.entry(seq, tile) & PAGE_ENTRY != 0;
                let want = range.contains(&(tile * TILE)) && self.policy.has_mean();
                assert_eq!(converted, want, "{label}: tile {tile} of {len} cells");
            }
        }
        // A reference for every tile that is converted: the tile alone, converted
        // as soon as it is full.
        let all = KvPolicy { exact_first_cells: 0, exact_newest_cells: 0, ..self.policy };
        let never =
            KvPolicy { exact_first_cells: usize::MAX / 2, exact_newest_cells: 0, ..self.policy };
        for tile in 0..len.div_ceil(TILE) {
            let entry = self.entry(seq, tile);
            let first = tile * TILE;
            let n = (len - first).min(TILE);
            for h in 0..heads {
                if entry & PAGE_ENTRY == 0 {
                    let mut reference = KvHead::new(never, d).unwrap();
                    for c in 0..n {
                        let (k, v) = cell_rows(seq.path[first + c], heads, d);
                        reference.append(&k[h * d..(h + 1) * d], &v[h * d..(h + 1) * d]).unwrap();
                    }
                    let base = entry as usize * ee + h * (TILE * 4 * d);
                    for c in 0..n {
                        let (rk, rv) = reference.exact(c).unwrap();
                        let (gk, gv) = (
                            &exact[base + c * 2 * d..base + (c + 1) * 2 * d],
                            &exact[base + TILE * 2 * d + c * 2 * d
                                ..base + TILE * 2 * d + (c + 1) * 2 * d],
                        );
                        assert!(gk == rk, "{label}: tile {tile} cell {c} head {h}: exact K");
                        assert!(gv == rv, "{label}: tile {tile} cell {c} head {h}: exact V");
                    }
                } else {
                    assert_eq!(n, TILE, "{label}: tile {tile} is converted before it is full");
                    let mut reference = KvHead::new(all, d).unwrap();
                    for c in 0..TILE {
                        let (k, v) = cell_rows(seq.path[first + c], heads, d);
                        reference.append(&k[h * d..(h + 1) * d], &v[h * d..(h + 1) * d]).unwrap();
                    }
                    let (unit, _) = reference.unit_of(0).unwrap();
                    let page = (entry & !PAGE_ENTRY) as usize;
                    let base = page * ce + h * ch;
                    assert!(
                        converted[base..base + km] == unit.k_mean[..],
                        "{label}: tile {tile} K mean"
                    );
                    assert!(
                        converted[base + km..base + km + TILE * rbk] == unit.k_rows[..],
                        "{label}: tile {tile} head {h}: converted K"
                    );
                    let vb = base + km + TILE * rbk;
                    assert!(
                        converted[vb..vb + vm] == unit.v_mean[..],
                        "{label}: tile {tile} V mean"
                    );
                    assert!(
                        converted[vb + vm..vb + vm + TILE * rbv] == unit.v_rows[..],
                        "{label}: tile {tile} head {h}: converted V"
                    );
                }
            }
        }
    }

    /// Attention of the last row of `seq` against the reference, relative to the
    /// largest output element.
    fn attention_error(&mut self, seq: &Seq) -> f64 {
        let len = seq.cells.len() as u32;
        self.attention_error_of(seq, std::slice::from_ref(&(0..len)), |planner, table, entries| {
            planner.dense(table, entries, 0, 1, len - 1)
        })
    }

    /// Attention of the last row of `seq` over the cells of `ranges`, in a plan
    /// that `plan` makes for the row of the sequence's table, against the
    /// reference, relative to the largest output element.
    fn attention_error_of(
        &mut self,
        seq: &Seq,
        ranges: &[std::ops::Range<u32>],
        plan: impl FnOnce(&mut Planner, u32, &[u32]),
    ) -> f64 {
        let geo = self.geo;
        let (d, g) = (geo.head_dim as usize, geo.q_per_kv as usize);
        let q_total = geo.kv_total as usize * g;
        let len = seq.cells.len() as usize;
        let mut rng = Rng(len as u64 + 5);
        let q: Vec<f32> = (0..q_total * d).map(|_| rng.gaussian()).collect();
        let q_dev = upload(self.device, &bytes_of(&q, f32::to_le_bytes));
        let out = zeroed(self.device, (q_total * d * 4) as u64);
        let table = seq.slot * self.stride;
        let entries = &self.pages.entries(&self.page_tab)[table as usize..];
        let config = PlanConfig {
            held_vecs: self.kernels.plan_config().held_vecs,
            ..PlanConfig::for_multiprocessors(self.device.info().multiprocessors)
        };
        let mut planner = Planner::new(geo, config, 1);
        plan(&mut planner, table, entries);
        let plan = planner.finish();
        let scratch = zeroed(self.device, plan.state_bytes(&geo));
        let buffers = plan.upload(self.device).unwrap();
        let args = AttendBuffers {
            tables: self.pages.table(DevicePtr::NULL),
            exact_pool: self.pages.exact(),
            converted_pool: self.converted.ptr(),
            far_pool: DevicePtr::NULL,
            far_in_host: false,
            far_map: DevicePtr::NULL,
            far_blocks: DevicePtr::NULL,
            q: q_dev.ptr(),
            gate: None,
            out: out.ptr(),
            scratch: scratch.ptr(),
        };
        let scale = 1.0 / (d as f32).sqrt();
        // SAFETY: the buffers have the sizes the plan and the geometry give.
        unsafe { self.kernels.attend(&self.stream, &geo, &buffers, &args, scale).unwrap() };
        self.stream.synchronize().unwrap();
        let got: Vec<f32> =
            download(&out).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let mut worst = 0.0f64;
        for (h, head) in seq.heads.iter().enumerate().take(geo.kv_heads as usize) {
            for gi in 0..g {
                let hg = h * g + gi;
                let cells: Vec<std::ops::Range<usize>> =
                    ranges.iter().map(|r| r.start as usize..r.end as usize).collect();
                let want = head.attend(&q[hg * d..(hg + 1) * d], scale, &cells).unwrap().output;
                let big = want.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30) as f64;
                for (w, k) in want.iter().zip(&got[hg * d..(hg + 1) * d]) {
                    worst = worst.max((f64::from(*w) - f64::from(*k)).abs() / big);
                }
            }
        }
        worst
    }

    fn end(&mut self, seq: Seq) {
        seq.cells.release(&mut self.pool);
        self.frees();
    }
}

fn tokens(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| rng.next() as u32).collect()
}

#[test]
fn a_lone_sequence_is_stored_the_way_kvhead_stores_it() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let pairs = [
            (KvFormat::Q4, KvFormat::Q4),
            (KvFormat::Q5, KvFormat::Q5),
            (KvFormat::Q7, KvFormat::Q6),
            (KvFormat::Q8, KvFormat::Q4),
            (KvFormat::F16, KvFormat::Q5),
        ];
        for (k, v) in pairs {
            for d in [256u32, 128] {
                let label = format!("{k}/{v} d={d} on {}", device.info().name);
                let policy = KvPolicy::new(k, v);
                let exact =
                    super::super::forms::exact_slots(policy.exact_newest_cells as u32, 1, 300, 0);
                let mut rig = Rig::new(device, k, v, d, exact, 16, 1);
                let mut seq = rig.seq(0);
                let mut rng = Rng(7);
                // A prompt in steps of various sizes, then decoding, a window of
                // drafts of which three are accepted, and more decoding.
                for n in [300usize, 1, 1, 150, 280, 1] {
                    let t = tokens(&mut rng, n);
                    rig.step(&mut [(&mut seq, t, false)]);
                }
                let t = tokens(&mut rng, 5);
                rig.step(&mut [(&mut seq, t, true)]);
                rig.accept(&mut seq, 5, 3);
                for _ in 0..70 {
                    let t = tokens(&mut rng, 1);
                    rig.step(&mut [(&mut seq, t, false)]);
                }
                rig.flush(&seq);
                rig.check(&seq, true, &label);
                let error = rig.attention_error(&seq);
                assert!(error < 6e-3, "{label}: attention is off by {error}");
                let (capacity, in_use) = rig.pages.slots();
                assert!(in_use <= capacity);
                rig.end(seq);
                let (_, in_use) = rig.pages.slots();
                assert_eq!(in_use, 0, "{label}: the slots of a sequence that ended are free");
            }
        }
    }
}

#[test]
fn sequences_that_share_pages_find_every_page_in_a_form_that_holds_its_text() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        for (k, v) in [(KvFormat::Q4, KvFormat::Q4), (KvFormat::Q5, KvFormat::Q5)] {
            let label = format!("{k}/{v} on {}", device.info().name);
            let policy = KvPolicy::new(k, v);
            let exact =
                super::super::forms::exact_slots(policy.exact_newest_cells as u32, 2, 300, 2);
            let mut rig = Rig::new(device, k, v, 256, exact, 40, 2);
            let mut rng = Rng(11);
            let mut a = rig.seq(0);
            for n in [300usize, 300, 100, 1, 1, 1] {
                let t = tokens(&mut rng, n);
                rig.step(&mut [(&mut a, t, false)]);
            }
            // B goes on from the end of A's text: it shares every page and copies
            // the partly used last one when it writes.
            let mut b = Seq {
                slot: 1,
                cells: a.cells.fork(&mut rig.pool),
                path: a.path.clone(),
                heads: Vec::new(),
            };
            rig.tabulate(&b, 0);
            let shared = a.cells.pages().to_vec();
            for (who, n) in [(1, 200usize), (0, 300), (1, 400), (0, 1), (1, 1)] {
                let t = tokens(&mut rng, n);
                if who == 0 {
                    rig.step(&mut [(&mut a, t, false)]);
                } else {
                    rig.step(&mut [(&mut b, t, false)]);
                }
            }
            assert_eq!(a.cells.pages()[..5], shared[..5], "{label}: the full pages stay shared");
            assert_ne!(a.cells.pages()[5], b.cells.pages()[5], "{label}: the last page was copied");
            rig.flush(&a);
            rig.check(&a, false, &format!("{label}: A"));
            rig.flush(&b);
            rig.check(&b, false, &format!("{label}: B"));
            // A step of both: neither finds a table that is out of date.
            let (ta, tb) = (tokens(&mut rng, 1), tokens(&mut rng, 1));
            rig.step(&mut [(&mut a, ta, false), (&mut b, tb, false)]);
            rig.flush(&a);
            rig.check(&a, false, &format!("{label}: A again"));
            rig.flush(&b);
            rig.check(&b, false, &format!("{label}: B again"));
            let (capacity, in_use) = rig.pages.slots();
            assert!(in_use <= capacity);
            rig.end(a);
            rig.flush(&b);
            rig.check(&b, false, &format!("{label}: B alone"));
            rig.end(b);
            assert_eq!(rig.pages.slots().1, 0, "{label}: nothing is left");
        }
    }
}

#[test]
fn a_cached_page_is_converted_to_make_room_and_keeps_its_text() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        let (k, v) = (KvFormat::Q4, KvFormat::Q4);
        let label = format!("{k}/{v} on {}", device.info().name);
        // Room for one sequence and a little more.
        let exact = super::super::forms::exact_slots(256, 1, 128, 0);
        let mut rig = Rig::new(device, k, v, 256, exact, 40, 2);
        let mut rng = Rng(21);
        let mut a = rig.seq(0);
        for _ in 0..8 {
            let t = tokens(&mut rng, 128);
            rig.step(&mut [(&mut a, t, false)]);
        }
        let t = tokens(&mut rng, 30);
        rig.step(&mut [(&mut a, t, false)]);
        let before = rig.pages.slots().1;
        // A ends; the cache keeps its pages, still exact where the window was.
        let mut cached = Seq {
            slot: 0,
            cells: a.cells.fork(&mut rig.pool),
            path: a.path.clone(),
            heads: Vec::new(),
        };
        rig.end(a);
        assert_eq!(rig.pages.slots().1, before, "{label}: the cache keeps the exact entries");
        // Another sequence needs the slots: pages of the cache are converted.
        let mut b = rig.seq(1);
        for _ in 0..6 {
            let t = tokens(&mut rng, 128);
            rig.step(&mut [(&mut b, t, false)]);
        }
        rig.flush(&b);
        rig.check(&b, false, &format!("{label}: B"));
        rig.flush(&cached);
        rig.check(&cached, false, &format!("{label}: the cache"));
        // A's own policy would convert tiles 1 to 5 of its 9 (the first and the
        // window of 1054 cells stay exact); pages beyond that were converted to
        // make room, and the partly used last page was not.
        let converted = (0..9).filter(|t| rig.entry(&cached, *t) & PAGE_ENTRY != 0).count();
        assert!(converted > 5, "{label}: {converted} of the cache's 9 tiles are converted");
        assert_eq!(rig.entry(&cached, 8) & PAGE_ENTRY, 0, "{label}: the last page is exact");
        cached.cells.truncate(&mut rig.pool, 0);
        rig.end(cached);
        rig.end(b);
        assert_eq!(rig.pages.slots().1, 0, "{label}: nothing is left");
    }
}

#[test]
fn the_table_of_a_new_group_is_zero_on_the_device_whatever_the_memory_held() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        // Memory that held something when it was freed, of the sizes the
        // group's table takes.
        for _ in 0..4 {
            let dirty = DeviceBuffer::new(device, 96 * 4).unwrap();
            dirty.write(0, &[0xAB; 96 * 4]).unwrap();
        }
        let rig = Rig::new(device, KvFormat::Q4, KvFormat::Q4, 256, 6, 16, 4);
        let table = download(rig.pages.own_table().expect("a table of its own"));
        assert!(
            table.iter().all(|b| *b == 0),
            "{}: the table starts as its mirror does",
            device.info().name
        );
    }
}

/// A group with a table of its own and no exact slots (the dense main group once K and V
/// lie partly in host memory, at the default Q8 or at F16) has no other writer for that
/// table than `prepare`: without a step's entries the append kernel writes into page 0 of
/// nothing.
#[test]
fn a_group_with_a_table_of_its_own_and_no_exact_slots_writes_its_table() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        for (k, v) in [(KvFormat::Q8, KvFormat::Q8), (KvFormat::F16, KvFormat::F16)] {
            let label = format!("{k}/{v} on {}", device.info().name);
            let mut rig = Rig::new(device, k, v, 128, 0, 16, 2);
            assert_eq!(rig.pages.slots().0, 0, "{label}: no exact slots");
            let mut seq = rig.seq(1);
            let grown = seq.cells.append(&mut rig.pool, 300).unwrap();
            assert_eq!(grown.first_cell, 0);
            rig.tabulate(&seq, 0);
            let reach = Reach { slot: 1, pos0: 0, rows: 300, writes: true, settles: true };
            rig.pages
                .prepare(
                    Some(&rig.kernels),
                    &rig.stream,
                    &[reach],
                    &rig.page_tab,
                    DevicePtr::NULL,
                    rig.converted.ptr(),
                    rig.status.ptr(),
                    false,
                )
                .unwrap();
            rig.stream.synchronize().unwrap();
            let table = download(rig.pages.own_table().expect("a table of its own"));
            let at = (seq.slot * rig.stride) as usize;
            for tile in 0..300usize.div_ceil(TILE) {
                let word = u32::from_le_bytes(
                    table[(at + tile) * 4..(at + tile) * 4 + 4].try_into().unwrap(),
                );
                assert_eq!(word, rig.page_tab[at + tile], "{label}: tile {tile} of the table");
                assert_ne!(word & PAGE_ENTRY, 0, "{label}: tile {tile} names a converted page");
                assert_eq!(word, rig.entry(&seq, tile), "{label}: the mirror follows the table");
            }
            rig.end(seq);
        }
    }
}

/// Flash-Next's attention (`qwen4exp`: two KV heads of 256 values, 12 query
/// heads to a KV head) over a K/V group, for every pair of formats: a
/// generated row, planned as the only row of a step, and a row whose cells a
/// selection lists, as a plan past the dense limit has it (lists of ranges cut
/// by the kind of entry), read what `KvHead` reads; and the group stores every
/// cell as `KvHead` stores it.
#[test]
fn flash_next_rows_read_what_kvhead_reads_for_every_pair_of_formats() {
    let Some(devices) = gpus() else { return };
    for device in devices {
        for k in KvFormat::ALL {
            for v in KvFormat::ALL {
                let label = format!("{k}/{v} on {}", device.info().name);
                let policy = KvPolicy::new(k, v);
                let newest = policy.exact_newest_cells as u32;
                // Formats without a tile mean keep no exact entries.
                let exact = match policy.has_mean() {
                    true => super::super::forms::exact_slots(newest, 1, 300, 0),
                    false => 0,
                };
                let mut rig = Rig::with_queries(device, k, v, 256, 12, exact, 16, 1);
                let mut seq = rig.seq(0);
                let mut rng = Rng(31);
                for n in [300usize, 1, 280, 150, 1] {
                    let t = tokens(&mut rng, n);
                    rig.step(&mut [(&mut seq, t, false)]);
                }
                let t = tokens(&mut rng, 4);
                rig.step(&mut [(&mut seq, t, true)]);
                rig.accept(&mut seq, 4, 2);
                for _ in 0..40 {
                    let t = tokens(&mut rng, 1);
                    rig.step(&mut [(&mut seq, t, false)]);
                }
                rig.flush(&seq);
                // The stored bytes where the formats have two forms (`f16` and
                // `q8` write every row into its page; their attention is checked
                // below as every other pair's).
                if policy.has_mean() {
                    rig.check(&seq, true, &label);
                }
                let len = seq.cells.len() as u32;
                let alone = rig.attention_error_of(
                    &seq,
                    std::slice::from_ref(&(0..len)),
                    |planner, table, entries| planner.window(table, entries, 0, 1, len - 1, None),
                );
                assert!(alone < 6e-3, "{label}: a generated row is off by {alone}");
                // Blocks the indexer might pick: in the first tile, in converted
                // tiles, across a tile's end, and the newest cells.
                let picked = [0..40, 200..330, 400..420, len - 260..len];
                let listed = rig.attention_error_of(&seq, &picked, |planner, table, entries| {
                    planner.sparse(table, entries, 0, len - 1, &picked)
                });
                assert!(listed < 6e-3, "{label}: a row of listed cells is off by {listed}");
                rig.end(seq);
                assert_eq!(rig.pages.slots().1, 0, "{label}: nothing is left");
            }
        }
    }
}

/// The runs of `first..first + n` as (start, end), for replays given as
/// (start, end).
fn runs(replay: &[(u32, u32)], first: u32, n: u32) -> Vec<(u32, u32)> {
    let replay: Vec<std::ops::Range<u32>> = replay.iter().map(|(a, b)| *a..*b).collect();
    writing_rows(&replay, first, n).map(|r| (r.start, r.end)).collect()
}

#[test]
fn a_step_without_replays_writes_all_its_rows_in_one_run() {
    assert_eq!(runs(&[], 0, 7), [(0, 7)]);
    assert_eq!(runs(&[], 5, 3), [(0, 3)]);
    assert!(runs(&[], 4, 0).is_empty());
}

#[test]
fn replayed_rows_are_left_out_of_the_runs() {
    // Rows 0..4 write, 4..9 replay, 9..12 write, 12..14 replay, 14..16 write.
    let replay = [(4, 9), (12, 14)];
    assert_eq!(runs(&replay, 0, 16), [(0, 4), (9, 12), (14, 16)]);
    // A group of rows 6..15 of that step: the runs count from its first row.
    assert_eq!(runs(&replay, 6, 9), [(3, 6), (8, 9)]);
    // A group inside a replay writes nothing.
    assert!(runs(&replay, 5, 3).is_empty());
    // A group that ends inside a replay.
    assert_eq!(runs(&replay, 2, 5), [(0, 2)]);
    // A step of replays alone.
    assert!(runs(&[(0, 6)], 0, 6).is_empty());
}

/// A draft window that reaches across the point where a tile leaves the newest cells has a
/// shadow row: the sequence's row with the leaving tile's converted entry, which its rows from
/// that point on read (#75); a window that does not reach across it, a prompt's rows and a
/// sequence without such a tile have none.
#[test]
fn a_window_across_a_tiles_leaving_point_reads_the_converted_entry_from_there_on() {
    use super::super::forms::Ahead;
    use super::shadows;
    use ares_cuda::Segment;
    let stride = 4;
    // Slot 0: pages 0, 1, 2 exact (no flag); slot 1: pages 10, 11.
    let entries = [0, 1, 2, 0, 10, 11, 0, 0];
    let converted = |page: u32| page | PAGE_ENTRY;
    let ahead = |slot: u32| (slot == 0).then_some(Ahead { slot: 0, from: 300, tile: 1, page: 1 });
    let window = |slot, pos0, n_rows| Segment { row0: 0, n_rows, slot, pos0, direct: false };
    let got = shadows(&[window(0, 298, 5), window(1, 298, 5)], &entries, stride, ahead, converted);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].slot, got[0].from), (0, 300));
    assert_eq!(got[0].entries, [0, 1 | PAGE_ENTRY, 2, 0]);
    // Not across the point: before it, from it on, or a prompt's rows.
    assert!(shadows(&[window(0, 290, 5)], &entries, stride, ahead, converted).is_empty());
    assert!(shadows(&[window(0, 300, 5)], &entries, stride, ahead, converted).is_empty());
    let prompt = Segment { direct: true, ..window(0, 298, 5) };
    assert!(shadows(&[prompt], &entries, stride, ahead, converted).is_empty());
}

#[test]
fn a_tree_rows_ranges_are_the_canonical_prefix_and_its_ancestor_rows() {
    use super::tree_row_cells;
    let cells = |base: u32, ancestors: &[u32]| -> Vec<(u32, u32)> {
        tree_row_cells(base, ancestors).into_iter().map(|r| (r.start, r.end)).collect()
    };
    // Rows 0 root, 1 child, 2 its child: cells base+row.
    assert_eq!(cells(3, &[0, 2]), [(0, 4), (5, 6)]);
    assert_eq!(cells(3, &[0, 1, 2]), [(0, 6)]);
    assert_eq!(cells(0, &[0]), [(0, 1)]);
}

/// The rows of a draft tree that reaches across the point where a tile leaves the newest cells
/// (`Group::ahead`): the nodes from that point on read the tile's converted entry, the ones
/// before it the exact one, a straight path and a branch alike, and each gives what `KvHead`
/// gives for the row behind its ancestors. Until #469 a node read the tile from the slot of the
/// exact pool that has the page's number: another tile's cells, or memory behind the pool. (The
/// pages here lie in the pool's numbers, so that the fault is a wrong value and not a fault of
/// the device.)
#[test]
fn a_draft_tree_across_a_tiles_leaving_point_reads_what_kvhead_reads() {
    use ares_cuda::Segment;
    // The rows' parents: a path of depth 5 (rows 0 to 5), a second child of row 3 at depth 4
    // with a child of its own, and a second child of the newest token's row.
    const PARENTS: [i32; 9] = [-1, 0, 1, 2, 3, 4, 3, 6, 0];
    let Some(devices) = gpus() else { return };
    for device in devices {
        for (k, v) in [(KvFormat::Q5, KvFormat::Q5), (KvFormat::Q4, KvFormat::Q4)] {
            let label = format!("{k}/{v} on {}", device.info().name);
            let policy = KvPolicy::new(k, v);
            let newest = policy.exact_newest_cells as u32;
            let exact = super::super::forms::exact_slots(newest, 2, 300, 2);
            let mut rig = Rig::new(device, k, v, 256, exact, 24, 2);
            let mut rng = Rng(41);
            // Another sequence takes the first pages and gives slots back as its tiles are
            // converted, so that our pages do not have the numbers of their slots.
            let mut other = rig.seq(1);
            for _ in 0..5 {
                let t = tokens(&mut rng, 130);
                rig.step(&mut [(&mut other, t, false)]);
            }
            // Tile 1 leaves the newest cells for the rows from `from` on: at depth 3 of the tree.
            let from = newest + 2 * TILE as u32;
            let base = from - 3;
            let mut seq = rig.seq(0);
            let mut text = tokens(&mut rng, base as usize);
            while !text.is_empty() {
                let rest = text.split_off(text.len().min(200));
                rig.step(&mut [(&mut seq, text, false)]);
                text = rest;
            }

            let n = PARENTS.len() as u32;
            let (d, g) = (rig.geo.head_dim as usize, rig.geo.q_per_kv as usize);
            let heads = rig.geo.kv_heads as usize;
            let grown = seq.cells.append(&mut rig.pool, u64::from(n)).unwrap();
            assert!(grown.copy.is_none());
            rig.tabulate(&seq, 0);
            rig.frees();
            let reach = Reach { slot: 0, pos0: base, rows: n, writes: true, settles: false };
            rig.pages
                .prepare(
                    Some(&rig.kernels),
                    &rig.stream,
                    &[reach],
                    &rig.page_tab,
                    DevicePtr::NULL,
                    rig.converted.ptr(),
                    rig.status.ptr(),
                    true,
                )
                .unwrap();
            let ahead = rig.pages.ahead(0).expect("a tile leaves the newest cells in the window");
            assert_eq!((ahead.tile, ahead.from), (1, from), "{label}");
            assert!(ahead.page < exact, "{label}: the page's number is in the exact pool");
            assert_ne!(rig.pages.exact_slot(ahead.page), Some(ahead.page), "{label}");

            // The nodes' K and V, by the text up to each, at their temporary cells.
            let mut paths: Vec<u64> = Vec::new();
            let (mut k_all, mut v_all, mut rows) = (Vec::new(), Vec::new(), Vec::new());
            for (l, parent) in PARENTS.iter().enumerate() {
                let before = match usize::try_from(*parent) {
                    Ok(parent) => paths[parent],
                    Err(_) => *seq.path.last().unwrap(),
                };
                let path = mix(before, 1000 + l as u32);
                paths.push(path);
                let (k, v) = cell_rows(path, heads, d);
                k_all.extend(k);
                v_all.extend(v);
                let pos = base + l as u32;
                rows.push(AttnRow { table: 0, pos, slot_base: 0, n_slots: 0 });
            }
            let config = PlanConfig {
                held_vecs: rig.kernels.plan_config().held_vecs,
                ..PlanConfig::for_multiprocessors(device.info().multiprocessors)
            };
            let mut planner = Planner::new(rig.geo, config, n);
            let segment = Segment { row0: 0, n_rows: n, slot: 0, pos0: base as i32, direct: false };
            let stride = rig.stride;
            let tab = &rig.page_tab;
            rig.pages.plan_rows(&mut planner, &[segment], &[true], &PARENTS, tab, stride);
            let plan = planner.finish();

            let q: Vec<f32> = (0..n as usize * heads * g * d).map(|_| rng.gaussian()).collect();
            let rows_dev = upload(device, &AttnRow::to_bytes(&rows));
            let k_dev = upload(device, &bytes_of(&k_all, f32::to_le_bytes));
            let v_dev = upload(device, &bytes_of(&v_all, f32::to_le_bytes));
            let q_dev = upload(device, &bytes_of(&q, f32::to_le_bytes));
            let out = zeroed(device, (q.len() * 4) as u64);
            let scratch = zeroed(device, plan.state_bytes(&rig.geo));
            let buffers = plan.upload(device).unwrap();
            let args = AttendBuffers {
                tables: rig.pages.table(DevicePtr::NULL),
                exact_pool: rig.pages.exact(),
                converted_pool: rig.converted.ptr(),
                far_pool: DevicePtr::NULL,
                far_in_host: false,
                far_map: DevicePtr::NULL,
                far_blocks: DevicePtr::NULL,
                q: q_dev.ptr(),
                gate: None,
                out: out.ptr(),
                scratch: scratch.ptr(),
            };
            let scale = 1.0 / (d as f32).sqrt();
            // SAFETY: the buffers have the sizes the geometry and the plan give; the table has
            // the entries the rows name.
            unsafe {
                rig.kernels
                    .append(
                        &rig.stream,
                        &rig.geo,
                        rows_dev.ptr(),
                        n,
                        k_dev.ptr(),
                        v_dev.ptr(),
                        rig.pages.table(DevicePtr::NULL),
                        rig.pages.exact(),
                        rig.converted.ptr(),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        rig.status.ptr(),
                    )
                    .unwrap();
                rig.kernels.attend(&rig.stream, &rig.geo, &buffers, &args, scale).unwrap();
            }
            rig.stream.synchronize().unwrap();
            let got: Vec<f32> =
                download(&out).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();

            for l in 0..PARENTS.len() {
                // The reference: a sequence of the text before the window and the node's path.
                let mut path = vec![l];
                while let Ok(parent) = usize::try_from(PARENTS[path[path.len() - 1]]) {
                    path.push(parent);
                }
                let depth = path.len() as u32 - 1;
                let text = seq.path.iter().copied().chain(path.iter().rev().map(|&r| paths[r]));
                let rows: Vec<_> = text.map(|hash| cell_rows(hash, heads, d)).collect();
                let cells = 0..rows.len();
                for h in 0..heads {
                    // The forms go by the cells before the row, `KvHead`'s by the row's too.
                    let newest = policy.exact_newest_cells + 1;
                    let before = KvPolicy { exact_newest_cells: newest, ..policy };
                    let mut head = KvHead::new(before, d).unwrap();
                    for (k, v) in &rows {
                        head.append(&k[h * d..(h + 1) * d], &v[h * d..(h + 1) * d]).unwrap();
                    }
                    for gi in 0..g {
                        let at = ((l * heads + h) * g + gi) * d;
                        let cells = std::slice::from_ref(&cells);
                        let want = head.attend(&q[at..at + d], scale, cells).unwrap().output;
                        let big = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                        let off = (want.iter().zip(&got[at..at + d]))
                            .fold(0.0f32, |m, (w, g)| m.max((w - g).abs()));
                        assert!(
                            off < 6e-3 * big,
                            "{label}: node {l} at depth {depth}, head {h} query {gi}: off by {off} \
                             of {big}"
                        );
                    }
                }
            }
            seq.cells.truncate(&mut rig.pool, 0);
            rig.end(seq);
            rig.end(other);
        }
    }
}
