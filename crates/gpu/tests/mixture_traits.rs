//! The mixture pipeline's kernels through `ares_gpu`'s traits ([`ExpertKernels`],
//! [`MixerKernels`]): a layer's router and experts, the drafter's present bytes and pick
//! counts, the prediction of later layers' picks, the picks of many rows, and the stream
//! mixer's pointwise kernels, written once for any backend, on CUDA and on Vulkan, and the two
//! backends held to each other. Each backend's kernels are held to references in their own
//! crate (`crates/cuda/tests/experts.rs`, `crates/vulkan/tests/experts.rs`, `tests/q4.rs` of
//! both); what this adds is that the traits reach the kernels with every argument in its place
//! on both backends, and that what Vulkan does not have it refuses by name.
//!
//! They open the GPUs, so they run only when both are asked for:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test mixture_traits -- --test-threads=1
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_gpu::{
    Cuda, DeviceBuffer as _, ExchangeKernels, ExpertForm, ExpertKernels, ExpertRowKernels,
    ExpertShape, Gpu, Kernels as _, MixerKernels, MixerMatrix, PrefillPath, Prune, PruneLayer,
    PruneRule, Stream as _, Vulkan,
};

/// Ends the process at once when it exits (see `tests/backends.rs`).
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

fn leave_at_exit() {
    unsafe extern "C" {
        fn on_exit(
            callback: extern "C" fn(i32, *mut std::ffi::c_void),
            arg: *mut std::ffi::c_void,
        ) -> i32;
    }
    // SAFETY: registering a function that ends the process; it uses no argument.
    unsafe { on_exit(leave, std::ptr::null_mut()) };
}

/// Numbers from a seed, the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// `n` values in `[-1, 1)`.
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| (self.next() >> 40) as f32 / 8_388_608.0 - 1.0).collect()
    }

    /// `values` weights of Q8_0: blocks of an f16 scale of 1/64 and 32 signed bytes.
    fn q8_0(&mut self, values: usize) -> Vec<u8> {
        (0..values / 32)
            .flat_map(|_| {
                let mut block = 0x2400u16.to_le_bytes().to_vec();
                block.extend((0..32).map(|_| (self.next() >> 56) as u8));
                block
            })
            .collect()
    }
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// What a step left in the buffers that the kernels write.
#[derive(Debug, Default)]
struct Written {
    floats: Vec<(&'static str, Vec<f32>)>,
    words: Vec<(&'static str, Vec<u32>)>,
}

/// A device's buffers and the stream of a step.
struct Step<'a, B: Gpu> {
    device: &'a B::Device,
    stream: B::Stream,
    buffers: Vec<B::DeviceBuffer>,
}

impl<'a, B: Gpu> Step<'a, B> {
    fn new(device: &'a B::Device) -> Self {
        Self { device, stream: B::Stream::new(device).unwrap(), buffers: Vec::new() }
    }

    /// A buffer that holds `bytes`, and its index.
    fn put(&mut self, bytes: &[u8]) -> usize {
        let buffer = B::DeviceBuffer::new(self.device, bytes.len().max(16) as u64).unwrap();
        if !bytes.is_empty() {
            buffer.write(0, bytes).unwrap();
        }
        self.buffers.push(buffer);
        self.buffers.len() - 1
    }

    fn zeros(&mut self, bytes: u64) -> usize {
        self.put(&vec![0u8; bytes as usize])
    }

    fn at(&self, buffer: usize) -> ares_gpu::DevicePtr {
        self.buffers[buffer].ptr()
    }

    fn read(&self, buffer: usize, bytes: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut out = vec![0u8; bytes];
        self.buffers[buffer].read(0, &mut out).unwrap();
        out
    }

    fn read_floats_at(&self, buffer: usize, offset: usize, n: usize) -> Vec<f32> {
        let bytes = self.read(buffer, offset + 4 * n);
        bytes[offset..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn read_floats(&self, buffer: usize, n: usize) -> Vec<f32> {
        self.read_floats_at(buffer, 0, n)
    }

    fn read_words_at(&self, buffer: usize, offset: usize, n: usize) -> Vec<u32> {
        let bytes = self.read(buffer, offset + 4 * n);
        bytes[offset..].as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }
}

/// The layer of the test: 96 experts of 512 x 128 in Q8_0, four picks a row.
const SHAPE: ExpertShape = ExpertShape {
    n_embd: 512,
    n_ff: 128,
    n_experts: 96,
    top_k: 4,
    gate_ty: GgmlType::Q8_0,
    down_ty: GgmlType::Q8_0,
    form: ExpertForm::PLAIN,
};

/// One layer's experts for a step of `rows` rows: the router and the route record, the
/// experts through the slot table (every expert in a slot, in reverse order), a pruned route
/// whose picks of the experts without a slot are skipped, the drafter's present bytes and pick
/// counts, the prediction of two later routers' picks, and the picks of 11 rows.
fn expert_step<B: Gpu>(device: &B::Device, rows: u32) -> Written {
    let shape = SHAPE;
    let (n, e) = (shape.n_embd as usize, shape.n_experts as usize);
    let mut rng = Rng(23 + u64::from(rows));
    let mut s = Step::<B>::new(device);
    let kernels = B::Kernels::load(device).unwrap();
    let experts = <B::ExpertKernels as ExpertKernels<B>>::load(device).unwrap();
    experts.measure(&shape, &[]).unwrap();
    let wide = 11u32;
    let x = s.put(&floats(&rng.floats(wide as usize * n)));
    let act = s.zeros(B::Kernels::quantized_activation_bytes(shape.n_embd, rows));
    let act_wide =
        s.zeros(B::Kernels::prefill_activation_bytes(PrefillPath::Int8, shape.n_embd, wide));
    unsafe {
        kernels.quantize_activations(&s.stream, s.at(x), s.at(act), shape.n_embd, rows).unwrap();
        kernels
            .prepare_prefill_activations(
                &s.stream,
                PrefillPath::Int8,
                s.at(x),
                s.at(act_wide),
                shape.n_embd,
                wide,
            )
            .unwrap();
    }
    let routers: Vec<usize> = (0..3).map(|_| s.put(&floats(&rng.floats(e * n)))).collect();
    let stride = shape.slot_bytes().unwrap() as usize;
    let gate = shape.pair_bytes().unwrap() as usize;
    let mut pool = Vec::with_capacity(e * stride);
    for _ in 0..e {
        pool.extend(rng.q8_0(2 * gate / 34 * 32));
        pool.extend(rng.q8_0(shape.down_bytes().unwrap() as usize / 34 * 32));
        pool.resize(pool.len().next_multiple_of(stride), 0);
    }
    let pool = s.put(&pool);
    let slots: Vec<u32> = (0..e as u32).map(|i| e as u32 - 1 - i).collect();
    let slot_table = s.put(&words(&slots));
    // A table with every third expert out of VRAM, for the drafter's layer.
    let sparse: Vec<u32> = (0..e as u32).map(|i| if i % 3 == 0 { u32::MAX } else { i }).collect();
    let sparse_table = s.put(&words(&sparse));
    let logits = s.zeros(3 * shape.logits_bytes(wide));
    let record = s.zeros(shape.record_bytes(rows));
    let pruned = s.zeros(shape.record_bytes(rows));
    let hidden = s.zeros(shape.hidden_bytes(rows));
    let out = s.zeros(u64::from(rows) * 4 * n as u64);
    let present = s.zeros(e as u64);
    let counts = s.zeros(4 * e as u64);
    let list_bytes = shape.predict_list_bytes(rows).next_multiple_of(4);
    let lists = s.zeros(2 * list_bytes);
    let picks = s.zeros(16 + 8 * u64::from(wide * shape.top_k));
    // The split router (logits, then select) into a record of its own; the experts again with
    // a host share that claims nothing and the count of groups; picks of 5 of the 11 rows into
    // the larger record (rows 6 to 10).
    let split_logits = s.zeros(shape.logits_bytes(rows));
    let split_record = s.zeros(shape.record_bytes(rows));
    let host = s.zeros(shape.host_share_bytes(rows));
    let out_shared = s.zeros(u64::from(rows) * 4 * n as u64);
    let wide_logits = s.zeros(shape.logits_bytes(wide));
    let picks_into = s.zeros(16 + 8 * u64::from(wide * shape.top_k));
    let (row0, part) = (6u32, 5u32);
    unsafe {
        experts
            .route(
                &s.stream,
                &shape,
                s.at(routers[0]),
                None,
                s.at(act),
                s.at(logits),
                s.at(slot_table),
                s.at(record),
                rows,
                7,
            )
            .unwrap();
        experts
            .experts(
                &s.stream,
                &shape,
                s.at(pool),
                s.at(slot_table).into(),
                None,
                s.at(record),
                s.at(act),
                s.at(hidden),
                s.at(out),
                None,
                rows,
                None,
            )
            .unwrap();
        experts.present(&s.stream, s.at(sparse_table), s.at(present), shape.n_experts).unwrap();
        let layer =
            PruneLayer { cached: s.at(present), near: ares_gpu::DevicePtr::NULL, near_count: 0 };
        experts
            .route_pruned(
                &s.stream,
                &shape,
                s.at(routers[0]),
                None,
                s.at(act),
                s.at(logits),
                s.at(sparse_table),
                s.at(pruned),
                rows,
                8,
                &Prune::new(PruneRule::Skip, 0),
                &layer,
            )
            .unwrap();
        experts.count_picks(&s.stream, &shape, s.at(pruned), s.at(counts), rows).unwrap();
        experts
            .predict(
                &s.stream,
                &shape,
                &[(s.at(routers[1]), None), (s.at(routers[2]), None)],
                s.at(act),
                s.at(logits),
                s.at(lists),
                list_bytes,
                rows,
                9,
            )
            .unwrap();
        experts
            .logits_rows(&s.stream, &shape, s.at(routers[0]), s.at(act_wide), s.at(logits), wide)
            .unwrap();
        experts.pick_rows(&s.stream, &shape, s.at(logits), None, s.at(picks), wide).unwrap();
        experts
            .logits(&s.stream, &shape, s.at(routers[0]), s.at(act), s.at(split_logits), rows)
            .unwrap();
        experts
            .select(
                &s.stream,
                &shape,
                s.at(split_logits),
                None,
                s.at(slot_table),
                s.at(split_record),
                rows,
                7,
            )
            .unwrap();
        experts
            .logits_rows(
                &s.stream,
                &shape,
                s.at(routers[0]),
                s.at(act_wide),
                s.at(wide_logits),
                wide,
            )
            .unwrap();
        let from = s.at(wide_logits).offset(u64::from(row0) * 4 * u64::from(shape.n_experts));
        experts
            .pick_rows_into(&s.stream, &shape, from, None, s.at(picks_into), part, row0, wide)
            .unwrap();
    }
    let cap = (rows * shape.top_k) as usize;
    // The distinct experts of the record: the groups of the launch with the host share.
    let mut ids = s.read_words_at(record, 16, cap);
    ids.sort_unstable();
    ids.dedup();
    unsafe {
        experts
            .experts(
                &s.stream,
                &shape,
                s.at(pool),
                s.at(slot_table).into(),
                None,
                s.at(record),
                s.at(act),
                s.at(hidden),
                s.at(out_shared),
                Some(s.at(host)),
                rows,
                Some(ids.len() as u32),
            )
            .unwrap();
    }
    // Every expert lies in a slot, so the host claims nothing and the sums are the same; the
    // split router writes the record of the fused one; the picks of rows 6 to 10 go where
    // `pick_rows` put them.
    let values = rows as usize * n;
    close("host share", &s.read_floats(out_shared, values), &s.read_floats(out, values));
    assert_eq!(s.read_words_at(split_record, 0, 4 + cap), s.read_words_at(record, 0, 4 + cap));
    close(
        "split router",
        &s.read_floats_at(split_record, 16 + 4 * cap, cap),
        &s.read_floats_at(record, 16 + 4 * cap, cap),
    );
    let wide_cap = (wide * shape.top_k) as usize;
    let (k, at) = (shape.top_k as usize, (row0 * shape.top_k) as usize);
    let into_ids = s.read_words_at(picks_into, 16, wide_cap);
    assert_eq!(into_ids[at..], s.read_words_at(picks, 16, wide_cap)[at..], "pick_rows_into ids");
    assert!(into_ids[..at].iter().all(|id| *id == 0), "rows before row0 untouched");
    let into_weights = s.read_floats_at(picks_into, 16 + 4 * wide_cap, wide_cap);
    let weights = s.read_floats_at(picks, 16 + 4 * wide_cap, wide_cap);
    close("pick_rows_into", &into_weights[at..at + part as usize * k], &weights[at..]);
    let present = s.read(present, e);
    assert!(present.iter().enumerate().all(|(i, b)| *b == u8::from(i % 3 != 0)), "present");
    Written {
        floats: vec![
            ("weights", s.read_floats_at(record, 16 + 4 * cap, cap)),
            ("pruned weights", s.read_floats_at(pruned, 16 + 4 * cap, cap)),
            ("out", s.read_floats(out, rows as usize * n)),
            ("wide weights", s.read_floats_at(picks, 16 + 4 * wide_cap, wide_cap)),
        ],
        words: vec![
            ("header", s.read_words_at(record, 0, 4)),
            ("ids", s.read_words_at(record, 16, cap)),
            ("pruned ids", s.read_words_at(pruned, 16, cap)),
            ("counts", s.read_words_at(counts, 0, e)),
            ("lists", s.read_words_at(lists, 0, 2 * list_bytes as usize / 4)),
            ("wide ids", s.read_words_at(picks, 16, wide_cap)),
        ],
    }
}

/// The many-row experts over 200 rows whose f16 activations come from two calls put together as
/// a pass puts its micro-batches together ([`ares_gpu::Kernels::f16_activation_sections`]), with
/// a third of the experts without an address: the plan, the output, and nothing for those. Plans the
/// host writes, half of the experts each and in tiles of other sizes, give the output bit for bit.
fn expert_rows_step<B: Gpu>(device: &B::Device) -> Written {
    let shape = SHAPE;
    let (n, rows, first) = (shape.n_embd, 200u32, 77u32);
    let mut rng = Rng(41);
    let mut s = Step::<B>::new(device);
    let kernels = B::Kernels::load(device).unwrap();
    assert_eq!(<B::ExpertRowKernels as ExpertRowKernels<B>>::unsupported(device), None);
    let experts = <B::ExpertRowKernels as ExpertRowKernels<B>>::load(device, &kernels).unwrap();
    experts.prepare(&[shape]).unwrap();
    let act_bytes = |rows| B::Kernels::prefill_activation_bytes(PrefillPath::F16, n, rows);
    let act = s.zeros(act_bytes(rows));
    let (_, factors) = B::Kernels::f16_activation_sections(n, rows);
    for (row0, part) in [(0, first), (first, rows - first)] {
        let x = s.put(&floats(&rng.floats((part * n) as usize)));
        let prepared = s.zeros(act_bytes(part));
        let (pitch, part_factors) = B::Kernels::f16_activation_sections(n, part);
        let (to, from) = (s.at(act), s.at(prepared));
        unsafe {
            kernels
                .prepare_prefill_activations(&s.stream, PrefillPath::F16, s.at(x), from, n, part)
                .unwrap();
            let bytes = (pitch * u64::from(part)) as usize;
            s.stream.copy(to.offset(pitch * u64::from(row0)), from, bytes).unwrap();
            let to = to.offset(factors + 4 * u64::from(row0));
            s.stream.copy(to, from.offset(part_factors), 4 * part as usize).unwrap();
        }
    }
    let stride = shape.slot_bytes().unwrap();
    let mut pool = Vec::new();
    for _ in 0..shape.n_experts {
        pool.extend(rng.q8_0(2 * shape.pair_bytes().unwrap() as usize / 34 * 32));
        pool.extend(rng.q8_0(shape.down_bytes().unwrap() as usize / 34 * 32));
        pool.resize(pool.len().next_multiple_of(stride as usize), 0);
    }
    let pool = s.put(&pool);
    let table: Vec<u8> = (0..u64::from(shape.n_experts))
        .map(|e| if e % 3 == 0 { 0 } else { s.at(pool).as_raw() + e * stride })
        .flat_map(u64::to_le_bytes)
        .collect();
    let table = s.put(&table);
    let picks: Vec<u32> = (0..rows)
        .flat_map(|_| {
            let e = (rng.next() >> 40) as u32;
            (0..shape.top_k).map(move |j| (e + 29 * j) % shape.n_experts)
        })
        .collect();
    let mut record = vec![0u8; 16];
    record.extend(words(&picks));
    record.extend(floats(&vec![0.25; picks.len()]));
    let record = s.put(&record);
    // One tile for both backends, so that the plans are the same bytes.
    let tile = 32;
    let plan_bytes = shape.rows_plan_bytes(rows, tile);
    let plan = s.zeros(plan_bytes);
    let hidden = s.zeros(shape.rows_hidden_bytes(rows));
    let out = s.zeros(u64::from(rows * n) * 4);
    let sum = s.zeros(shape.rows_sum_bytes(rows));
    let cpu = s.put(&floats(&rng.floats((3 * n) as usize)));
    unsafe {
        experts.plan_rows(&s.stream, &shape, rows, tile, s.at(record), s.at(plan), 5).unwrap();
        experts
            .rows_experts(
                &s.stream,
                &shape,
                rows,
                tile,
                s.at(table).into(),
                s.at(plan),
                s.at(act),
                s.at(hidden),
                s.at(sum),
            )
            .unwrap();
        // Sums of the CPU for rows 5 to 7, then every row's sum into its output.
        let at = s.at(act).offset(factors);
        let to = s.at(sum).offset(8 * 5 * u64::from(n));
        experts.rows_sum_add(&s.stream, &shape, 3, at.offset(4 * 5), to, s.at(cpu)).unwrap();
        experts.rows_sum_fold(&s.stream, &shape, rows, at, s.at(out), s.at(sum)).unwrap();
    }
    let (planned, planned_sum) =
        (s.zeros(u64::from(rows * n) * 4), s.zeros(shape.rows_sum_bytes(rows)));
    for (half, tile) in [(0, 8usize), (1, 16)] {
        let (mut items, mut pairs) = (Vec::new(), Vec::new());
        for expert in (0..shape.n_experts).filter(|e| e % 3 != 0 && e % 2 == half) {
            let of: Vec<(u32, f32)> = (0..picks.len())
                .filter(|p| picks[*p] == expert)
                .map(|p| (p as u32 / shape.top_k, 0.25))
                .collect();
            for item in of.chunks(tile) {
                let (first, count) = (pairs.len() as u32, item.len() as u32);
                items.push(ares_gpu::RowsItem { expert, first, count });
                pairs.extend_from_slice(item);
            }
        }
        let (n_pairs, tile) = (pairs.len() as u32, tile as u32);
        let layout = ares_gpu::RowsPlanLayout::new(shape.n_experts, n_pairs, tile);
        let mut bytes = vec![0u8; layout.written_bytes() as usize];
        layout.write(&items, &pairs, &mut bytes).unwrap();
        assert!(layout.write(&items, &pairs[1..], &mut bytes).is_err(), "pairs of no item");
        layout.write(&items, &pairs, &mut bytes).unwrap();
        let at = s.put(&bytes);
        type Kernels<B> = <B as Gpu>::ExpertRowKernels;
        let held = Kernels::<B>::planned_hidden_bytes(&shape, rows, n_pairs);
        let hidden = s.zeros(held);
        let (at, items) = (s.at(at), items.len() as u32);
        let form = ares_gpu::RowsForm::Halves;
        let plan = ares_gpu::PlannedRows { at, pairs: n_pairs, items, tile, held, form };
        let (table, act, hidden) = (s.at(table).into(), s.at(act), s.at(hidden));
        // SAFETY: as below; it is refused before anything is launched.
        let short = unsafe {
            let short = ares_gpu::PlannedRows { held: shape.pairs_hidden_bytes(1), ..plan };
            let to = s.at(planned_sum);
            experts.planned_experts(&s.stream, &shape, rows, short, table, act, hidden, to)
        };
        assert!(short.is_err(), "a buffer for one pair and a plan of {n_pairs}");
        // SAFETY: the plan is of the layout its numbers say, the buffers of the rows' and its sizes.
        unsafe {
            experts
                .planned_experts(
                    &s.stream,
                    &shape,
                    rows,
                    plan,
                    table,
                    act,
                    hidden,
                    s.at(planned_sum),
                )
                .unwrap();
        }
    }
    unsafe {
        let at = s.at(act).offset(factors);
        let to = s.at(planned_sum).offset(8 * 5 * u64::from(n));
        experts.rows_sum_add(&s.stream, &shape, 3, at.offset(4 * 5), to, s.at(cpu)).unwrap();
        let (to, sum) = (s.at(planned), s.at(planned_sum));
        experts.rows_sum_fold(&s.stream, &shape, rows, at, to, sum).unwrap();
    }
    let values = (rows * n) as usize;
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert!(bits(s.read_floats(planned, values)) == bits(s.read_floats(out, values)), "planned");
    let bytes = s.read(plan, plan_bytes as usize);
    let read = ares_gpu::RowsPlan::parse(&bytes, &shape, rows, tile).unwrap();
    let missing = picks.iter().filter(|e| **e % 3 == 0).count() as u32;
    assert_eq!(read.missing_pairs(), missing);
    let mut sorted: Vec<u32> = vec![read.n_items(), read.n_valid(), read.token()];
    sorted.extend(read.items().flat_map(|i| [i.expert, i.first, i.count]));
    sorted.extend((0..read.n_valid()).map(|p| read.pair_row(p)));
    Written {
        floats: vec![("many rows", s.read_floats(out, (rows * n) as usize))],
        words: vec![("plan", sorted)],
    }
}

/// The stream mixer's separate kernels over a step of three rows of four streams of 256
/// values: the norm, the write, the write with the next norm, the squash of a rank of 32, the
/// shared expert's gate and the gated mean as quantized activations.
fn mixer_step<B: Gpu>(device: &B::Device) -> Written {
    let (rows, hc, n, rank) = (3u32, 4u32, 256u32, 32u32);
    let wide = (rows * hc * n) as usize;
    let mut rng = Rng(31);
    let mut s = Step::<B>::new(device);
    let mixer = <B::MixerKernels as MixerKernels<B>>::load(device).unwrap();
    let r = s.put(&floats(&rng.floats(wide)));
    let norm = s.put(&floats(&rng.floats((hc * n) as usize)));
    let xn = s.zeros(4 * wide as u64);
    let block_out = s.put(&floats(&rng.floats((rows * n) as usize)));
    let inj = s.put(&floats(&rng.floats((rows * hc) as usize)));
    let xn2 = s.zeros(4 * wide as u64);
    let down = s.put(&floats(&rng.floats((rows * rank) as usize)));
    let lo = s.zeros(u64::from(4 * rows * rank));
    let gate_s = s.put(&floats(&rng.floats(rows as usize)));
    let gated = s.zeros(u64::from(4 * rows * n));
    let gate = s.put(&floats(&rng.floats(wide)));
    let act_bytes = ares_quant::act::Layout::of(u64::from(rows * n)).bytes;
    let act = s.zeros(act_bytes);
    unsafe {
        mixer.stream_norm(&s.stream, s.at(r), s.at(norm), s.at(xn), rows, hc, n, 1e-6).unwrap();
        mixer.stream_write(&s.stream, s.at(r), s.at(block_out), s.at(inj), rows, hc, n).unwrap();
        mixer
            .stream_write_norm(
                &s.stream,
                s.at(r),
                s.at(block_out),
                s.at(inj),
                s.at(norm),
                s.at(xn2),
                rows,
                hc,
                n,
                1e-6,
            )
            .unwrap();
        mixer.squash(&s.stream, s.at(down), s.at(lo), rows * rank, hc).unwrap();
        mixer.gate_scale(&s.stream, s.at(block_out), s.at(gate_s), s.at(gated), rows, n).unwrap();
        mixer.mix_quant(&s.stream, s.at(xn2), s.at(gate), s.at(act), rows, hc, n).unwrap();
    }
    let values_at = ares_quant::act::Layout::of(u64::from(rows * n)).values_at as usize;
    Written {
        floats: vec![
            ("xn", s.read_floats(xn, wide)),
            ("r", s.read_floats(r, wide)),
            ("xn after the write", s.read_floats(xn2, wide)),
            ("lo", s.read_floats(lo, (rows * rank) as usize)),
            ("gated", s.read_floats(gated, (rows * n) as usize)),
            ("gated mean", s.read_floats_at(act, values_at, (rows * n) as usize)),
        ],
        words: Vec::new(),
    }
}

/// A matrix of `rows` rows of `values` values in `ty` (Q8_0, BF16 or F32), small values.
fn matrix(rng: &mut Rng, ty: GgmlType, rows: usize, values: usize) -> Vec<u8> {
    match ty {
        GgmlType::Q8_0 => rng.q8_0(rows * values),
        GgmlType::BF16 => rng
            .floats(rows * values)
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => floats(&rng.floats(rows * values).iter().map(|x| x / 16.0).collect::<Vec<_>>()),
    }
}

/// A fused read of a mixer of `hc` streams of `n` values and a rank of `rank` for `rows` rows:
/// the write of the last half block, the norm, `down` and `inject` (`read_down`), then the
/// squash, `up`, the gated mean as quantized activations and the inject values (`read_up`).
/// Vulkan's fused read is not its choice (`reads_fused` is false: it is slower than the
/// separate kernels), but its kernels run through the trait all the same.
fn fused_step<B: Gpu>(
    device: &B::Device,
    rows: u32,
    types: [GgmlType; 3],
    (hc, n, rank): (u32, u32, u32),
) -> Written {
    let mixer = <B::MixerKernels as MixerKernels<B>>::load(device).unwrap();
    let wide = (rows * hc * n) as usize;
    let mut rng = Rng(41 + u64::from(rows) + u64::from(n));
    let mut s = Step::<B>::new(device);
    let r_src = s.put(&floats(&rng.floats(wide)));
    let r_dst = s.zeros(4 * wide as u64);
    let own = s.put(&floats(&rng.floats((rows * n) as usize)));
    let inj = s.put(&floats(&rng.floats((rows * hc) as usize)));
    let norm = s.put(&floats(&rng.floats((hc * n) as usize)));
    let xn = s.zeros(4 * wide as u64);
    let [down_ty, inject_ty, up_ty] = types;
    let down = s.put(&matrix(&mut rng, down_ty, rank as usize, (hc * n) as usize));
    let inject = s.put(&matrix(&mut rng, inject_ty, hc as usize, (hc * n) as usize));
    let up = s.put(&matrix(&mut rng, up_ty, (hc * n) as usize, rank as usize));
    let partials = s.zeros(4 * <B::MixerKernels as MixerKernels<B>>::read_partials(rows, hc, rank));
    let layout = ares_quant::act::Layout::of(u64::from(rows * n));
    let act = s.zeros(layout.bytes);
    let inj_out = s.zeros(u64::from(4 * rows * hc));
    unsafe {
        mixer
            .read_down(
                &s.stream,
                s.at(r_src),
                s.at(r_dst),
                Some(ares_gpu::ReadWrite { own: Some(s.at(own)), inj: s.at(inj), peers: None }),
                Some((
                    s.at(norm),
                    s.at(xn),
                    MixerMatrix { ptr: s.at(down), ty: down_ty },
                    Some(MixerMatrix { ptr: s.at(inject), ty: inject_ty }),
                )),
                s.at(partials),
                rows,
                hc,
                n,
                rank,
                1e-6,
            )
            .unwrap();
        mixer
            .read_up(
                &s.stream,
                s.at(xn),
                s.at(partials),
                MixerMatrix { ptr: s.at(up), ty: up_ty },
                s.at(act),
                Some(s.at(inj_out)),
                None,
                rows,
                hc,
                n,
                rank,
            )
            .unwrap();
    }
    Written {
        floats: vec![
            ("r", s.read_floats(r_dst, wide)),
            ("xn", s.read_floats(xn, wide)),
            ("mean", s.read_floats_at(act, layout.values_at as usize, (rows * n) as usize)),
            ("inject", s.read_floats(inj_out, (rows * hc) as usize)),
        ],
        words: Vec::new(),
    }
}

/// The products the stream mixer's separate read takes (`Kernels::matvec_exact`) of a mixer's
/// three matrices for `rows` rows, in Q8_0, BF16 and F32, and the path of a wide step as chosen
/// so far (`Kernels::prefill_choice`), which both backends give without measuring.
fn exact_step<B: Gpu>(device: &B::Device, rows: u32) -> Written {
    let (n_in, n_out) = (2048u32, 320u32);
    let kernels = B::Kernels::load(device).unwrap();
    let mut rng = Rng(53 + u64::from(rows));
    let mut s = Step::<B>::new(device);
    let x = s.put(&floats(&rng.floats((rows * n_in) as usize)));
    let act = s.zeros(B::Kernels::quantized_activation_bytes(n_in, rows));
    unsafe { kernels.quantize_activations(&s.stream, s.at(x), s.at(act), n_in, rows).unwrap() };
    let mut written = Written::default();
    for (name, ty) in [("Q8_0", GgmlType::Q8_0), ("BF16", GgmlType::BF16), ("F32", GgmlType::F32)] {
        let w = s.put(&matrix(&mut rng, ty, n_out as usize, n_in as usize));
        let y = s.zeros(u64::from(4 * rows * n_out));
        unsafe {
            kernels
                .matvec_exact(&s.stream, ty, s.at(w).into(), s.at(act), s.at(y), n_in, n_out, rows)
                .unwrap();
        }
        written.floats.push((name, s.read_floats(y, (rows * n_out) as usize)));
        let choice = kernels.prefill_choice(ty).unwrap();
        assert_eq!(choice.ty, ty);
        assert!(!choice.measured, "{name}: nothing was measured");
    }
    written
}

/// `a` and `b` within `1e-5` of the largest of `b` (the same kernels, summed in another order).
fn close(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= 1e-5 * scale, "{what}: {worst} of {scale}");
}

/// The two backends' results agree: values within `1e-4` of the largest of their buffer,
/// words exactly.
fn agree(what: &str, cuda: &Written, vulkan: &Written) {
    for ((name, a), (_, b)) in cuda.floats.iter().zip(&vulkan.floats) {
        assert_eq!(a.len(), b.len(), "{what}: {name}");
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(a.iter().all(|v| v.is_finite()), "{what}: {name}");
        eprintln!("{what}: {name}: {:.1e} of {scale:.2}", worst / scale);
        assert!(worst <= 1e-4 * scale, "{what}: {name}: {worst} of {scale}");
    }
    for ((name, a), (_, b)) in cuda.words.iter().zip(&vulkan.words) {
        assert_eq!(a, b, "{what}: {name}");
    }
}

/// What Vulkan does not have, it refuses by name: the experts and their price in RAM, and the
/// exchange with a peer device (alone or in a fused read).
fn vulkan_refusals(device: &ares_vulkan::Device) {
    let experts = <<Vulkan as Gpu>::ExpertKernels as ExpertKernels<Vulkan>>::load(device).unwrap();
    let error = experts.price_in_ram(&SHAPE).unwrap_err().to_string();
    assert!(error.contains("in RAM"), "{error}");
    let q4 = <<Vulkan as Gpu>::MixerKernels as MixerKernels<Vulkan>>::load(device).unwrap();
    let stream = ares_vulkan::Stream::new(device).unwrap();
    let null = ares_gpu::DevicePtr::NULL;
    let matrix = MixerMatrix { ptr: null, ty: GgmlType::F32 };
    // A read that exchanges with a peer is refused before anything is launched.
    let peer = ares_gpu::Departures { list: null, count: 1, token: 1 };
    let error = unsafe {
        MixerKernels::<Vulkan>::read_up(
            &q4,
            &stream,
            null,
            null,
            matrix,
            null,
            None,
            Some(peer),
            1,
            4,
            256,
            32,
        )
    };
    let error = error.unwrap_err().to_string();
    assert!(error.contains("peer"), "{error}");
    let error = unsafe {
        ExchangeKernels::<Vulkan>::route_recv(
            &q4,
            &stream,
            ares_gpu::Arrival { data: null, flags: null, token: 0 },
            null,
            1,
        )
    };
    let error = error.unwrap_err().to_string();
    assert!(error.contains("peer's memory"), "{error}");
}

#[test]
fn the_experts_and_the_mixer_give_the_same_on_both_backends_through_the_traits() {
    if std::env::var_os("ARES_TEST_CUDA").is_none()
        || std::env::var_os("ARES_TEST_VULKAN").is_none()
    {
        eprintln!(
            "skipped: set ARES_TEST_CUDA=1 and ARES_TEST_VULKAN=1 to run the tests that open GPUs"
        );
        return;
    }
    let cuda = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    let experts_cuda: Vec<Written> = [1, 3, 8].map(|rows| expert_step::<Cuda>(&cuda, rows)).into();
    let mixer_cuda = mixer_step::<Cuda>(&cuda);
    let rows_cuda = expert_rows_step::<Cuda>(&cuda);
    let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
    let Some(&ordinal) = ordinals.first() else {
        eprintln!("skipped on Vulkan: the switches leave no device (the reasons are above)");
        return;
    };
    leave_at_exit();
    let vulkan = ares_vulkan::Device::open(ordinal).unwrap();
    for (rows, cuda) in [1, 3, 8].into_iter().zip(&experts_cuda) {
        agree(&format!("experts of {rows} rows"), cuda, &expert_step::<Vulkan>(&vulkan, rows));
    }
    agree("mixer", &mixer_cuda, &mixer_step::<Vulkan>(&vulkan));
    agree("experts of 200 rows", &rows_cuda, &expert_rows_step::<Vulkan>(&vulkan));
    let (q8, bf16) = (GgmlType::Q8_0, GgmlType::BF16);
    // The small mixer, and the bench's shapes (Flash-Next's 4 x 2560 of rank 320 and the 35B's
    // 4 x 2048 of rank 256): streams wider than one pass of the shaders, and a BF16 `up` of
    // rank 320, which the stage holds 16 rows of at a time.
    for shape in [(4, 512, 64), (4, 2560, 320), (4, 2048, 256)] {
        for types in [[q8, q8, q8], [bf16, GgmlType::F32, q8], [q8, q8, bf16]] {
            for rows in [1, 3, 8] {
                let what = format!("fused read of {rows} rows, {shape:?}, {types:?}");
                agree(
                    &what,
                    &fused_step::<Cuda>(&cuda, rows, types, shape),
                    &fused_step::<Vulkan>(&vulkan, rows, types, shape),
                );
            }
        }
    }
    for rows in [1, 3, 8] {
        agree(
            &format!("exact products of {rows} rows"),
            &exact_step::<Cuda>(&cuda, rows),
            &exact_step::<Vulkan>(&vulkan, rows),
        );
    }
    vulkan_refusals(&vulkan);
    // Keep the device to the end of the process (see `leave`).
    std::mem::forget(vulkan);
}
