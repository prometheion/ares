//! Tests of the many-row kernels of the mixture of experts (`ExpertRowKernels`), the twins of
//! `crates/cuda/tests/expert_rows.rs`: the same layers, references and bounds.
//!
//! They open the GPUs, so they run only with `ARES_TEST_VULKAN=1`; with
//! `ARES_TEST_VULKAN_PLAIN=1` as well, the kernels on tiles in shared memory run:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test expert_rows -- --test-threads=1 --nocapture
//! ```
//!
//! `ARES_TEST_GGUF=<first part of a mixture's file>` adds the check on the real expert tensors of
//! one layer of each type the file has.
//!
//! What is checked, against `ares_quant` and f64 arithmetic as the exact result:
//!
//! - *The plan* equals the sort a CPU makes, for plans of one block of pairs and of several.
//! - *The products*: the hidden values and the output of every type and tile against the exact
//!   layer, and the hidden values of a row bit for bit alone and in a batch.
//! - *Missing experts* (no address) add nothing, are reported and are not read.
//! - *The rows' sums* are the same bits whatever the order of the adds: the experts in one call or
//!   divided between calls in any order, sums added from elsewhere (the CPU's) before, between or
//!   after them, and run after run.

use ares_core::GgmlType;
use std::sync::OnceLock;

use ares_testing::Rng;
use ares_testing::blocks::{blocks_of, random_blocks_of_one_size, real_blocks};
use ares_vulkan::{
    Activation, BiasOn, Device, DeviceBuffer, ExpertForm, ExpertRowKernels, ExpertShape,
    ExpertTable, Kernels, PrefillPath, ROWS_TILES, RouterForm, RowsPlan, Score, Stream,
    test_devices,
};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// Ends the process at once when it exits (the NVIDIA driver crashes in its exit handlers after
/// many pipelines; see `tests/mmvq.rs`).
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

/// A device with the kernels, loaded once: a load measures the device.
struct Gpu {
    device: Device,
    kernels: Kernels,
    rows: ExpertRowKernels,
}

/// The devices every test shares. With `ARES_TEST_VULKAN` set, a device that refuses the kernels
/// is named, and a run in which every device refuses them fails.
fn gpus() -> Option<&'static [Gpu]> {
    static GPUS: OnceLock<Option<Vec<Gpu>>> = OnceLock::new();
    GPUS.get_or_init(|| {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return None;
        }
        let opened: Vec<Gpu> = test_devices()
            .expect("the Vulkan loader")
            .into_iter()
            .filter_map(|i| {
                let device = Device::open(i).expect("open device");
                let kernels = Kernels::load(&device).expect("load kernels");
                match ExpertRowKernels::load(&kernels) {
                    Ok(rows) => {
                        eprintln!("{}: the kernels on {:?}", device.info().name, rows.family());
                        Some(Gpu { device, kernels, rows })
                    }
                    Err(e) => {
                        eprintln!("skipped on {}: {e}", device.info().name);
                        None
                    }
                }
            })
            .collect();
        unsafe extern "C" {
            fn on_exit(
                callback: extern "C" fn(i32, *mut std::ffi::c_void),
                arg: *mut std::ffi::c_void,
            ) -> i32;
        }
        // SAFETY: registering a function that ends the process; it uses no argument.
        unsafe { on_exit(leave, std::ptr::null_mut()) };
        assert!(!opened.is_empty(), "ARES_TEST_VULKAN is set and no device runs the kernels");
        Some(opened)
    })
    .as_deref()
}

/// A number below `n`, from the high bits of the generator.
fn below(rng: &mut Rng, n: u32) -> u32 {
    (rng.next() >> 33) as u32 % n
}

/// A layer to test on: its shape and a way to get an expert's matrices.
struct Layer<'a> {
    name: String,
    shape: ExpertShape,
    /// Expert -> (gate, up, down) in the file's bytes.
    expert: Box<dyn Fn(u32) -> [Vec<u8>; 3] + 'a>,
}

fn synthetic_layer(gate_ty: GgmlType, n_experts: u32, top_k: u32, seed: u64) -> Layer<'static> {
    synthetic_layer_of(gate_ty, GgmlType::Q2_0, n_experts, top_k, seed)
}

/// A layer with gate and up of `gate_ty` and down of `down_ty`: rows of 512 values for
/// gate and up, and for down of 128 or of the type's block if that is larger.
fn synthetic_layer_of(
    gate_ty: GgmlType,
    down_ty: GgmlType,
    n_experts: u32,
    top_k: u32,
    seed: u64,
) -> Layer<'static> {
    synthetic_layer_in(gate_ty, down_ty, Activation::PLAIN, n_experts, top_k, seed)
}

/// [`synthetic_layer_of`] with experts of `activation`: of two matrices for one without a gate.
fn synthetic_layer_in(
    gate_ty: GgmlType,
    down_ty: GgmlType,
    activation: Activation,
    n_experts: u32,
    top_k: u32,
    seed: u64,
) -> Layer<'static> {
    let n_ff = down_ty.block_values().max(128);
    let shape = ExpertShape {
        n_embd: 512,
        n_ff,
        n_experts,
        top_k,
        gate_ty,
        down_ty,
        form: ExpertForm { activation, ..ExpertForm::PLAIN },
    };
    layer_of(
        format!("synthetic {gate_ty} and {down_ty}, {activation:?}"),
        shape,
        seed,
        &mut random_blocks_of_one_size,
    )
}

/// A layer of `shape` with experts whose matrices are the blocks that
/// `blocks(rng, type, number of blocks)` gives.
fn layer_of(
    name: String,
    shape: ExpertShape,
    seed: u64,
    blocks: &mut dyn FnMut(&mut Rng, GgmlType, usize) -> Vec<u8>,
) -> Layer<'static> {
    let (gate_ty, down_ty) = (shape.gate_ty, shape.down_ty);
    let mut rng = Rng(seed);
    let gate_blocks = (shape.pair_rows() * shape.n_embd / gate_ty.block_values()) as usize;
    let down_blocks = (shape.n_embd * shape.n_ff / down_ty.block_values()) as usize;
    let experts: Vec<[Vec<u8>; 3]> = (0..shape.n_experts)
        .map(|_| {
            [
                blocks(&mut rng, gate_ty, gate_blocks),
                blocks(&mut rng, gate_ty, gate_blocks),
                blocks(&mut rng, down_ty, down_blocks),
            ]
        })
        .collect();
    Layer { name, shape, expert: Box::new(move |e| experts[e as usize].clone()) }
}

/// The picks of the rows: `n_rows * top_k` expert ids and as many weights.
struct Picks {
    ids: Vec<u32>,
    weights: Vec<f32>,
}

impl Picks {
    /// The route record the plan reads: a header of 16 bytes, the ids, the weights.
    fn record(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; 16];
        bytes.extend(self.ids.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(f32_bytes(&self.weights));
        bytes
    }
}

enum Pattern {
    /// Each row picks `top_k` different experts at random.
    Random,
    /// Every row picks expert 5 first, and others at random.
    OneExpertTakesEveryRow,
    /// Row `r` picks experts `r * top_k ..`: no expert has two pairs.
    EveryRowDifferent,
    /// The first rows pick all the same experts, the rest random: runs that are not
    /// whole tiles.
    Skewed,
}

fn picks(pattern: &Pattern, shape: &ExpertShape, n_rows: u32, rng: &mut Rng) -> Picks {
    let k = shape.top_k;
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for row in 0..n_rows {
        let mut chosen: Vec<u32> = Vec::new();
        match pattern {
            Pattern::Random => {}
            Pattern::OneExpertTakesEveryRow => chosen.push(5),
            Pattern::EveryRowDifferent => {
                chosen.extend((0..k).map(|j| (row * k + j) % shape.n_experts));
            }
            Pattern::Skewed => {
                if row % 3 != 2 {
                    chosen.extend([2, 3]);
                }
            }
        }
        while chosen.len() < k as usize {
            let e = below(rng, shape.n_experts);
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        let raw: Vec<f32> = (0..k).map(|_| 0.05 + (rng.unit() + 1.0)).collect();
        let sum: f32 = raw.iter().sum();
        ids.extend(chosen);
        weights.extend(raw.iter().map(|w| w / sum));
    }
    Picks { ids, weights }
}

/// The plan a CPU makes: for each expert its pairs in order, as (row, weight, pair).
fn cpu_plan(shape: &ExpertShape, picks: &Picks) -> Vec<Vec<(u32, f32, u32)>> {
    let mut by_expert = vec![Vec::new(); shape.n_experts as usize];
    for (pair, (id, weight)) in picks.ids.iter().zip(&picks.weights).enumerate() {
        if *id < shape.n_experts {
            by_expert[*id as usize].push((pair as u32 / shape.top_k, *weight, pair as u32));
        }
    }
    by_expert
}

fn check_plan(shape: &ExpertShape, picks: &Picks, plan: &RowsPlan<'_>, tile: u32, what: &str) {
    let by_expert = cpu_plan(shape, picks);
    let n_valid: usize = by_expert.iter().map(Vec::len).sum();
    assert_eq!(plan.n_valid() as usize, n_valid, "{what}: valid pairs");
    let mut first = 0u32;
    let mut items = plan.items();
    for (expert, pairs) in by_expert.iter().enumerate() {
        assert_eq!(plan.first(expert as u32), first, "{what}: first position of expert {expert}");
        assert_eq!(plan.count(expert as u32) as usize, pairs.len(), "{what}: count of {expert}");
        for (i, (row, weight, pair)) in pairs.iter().enumerate() {
            let pos = first + i as u32;
            assert_eq!(plan.pair_row(pos), *row, "{what}: row at {pos}");
            assert_eq!(plan.pair_weight(pos), *weight, "{what}: weight at {pos}");
            assert_eq!(plan.position(*pair), Some(pos), "{what}: position of pair {pair}");
        }
        let mut left = pairs.len() as u32;
        let mut at = first;
        while left > 0 {
            let item = items.next().unwrap_or_else(|| panic!("{what}: too few items"));
            let count = left.min(tile);
            assert_eq!((item.expert, item.first, item.count), (expert as u32, at, count), "{what}");
            left -= count;
            at += count;
        }
        first += pairs.len() as u32;
    }
    assert!(items.next().is_none(), "{what}: too many items");
    assert_eq!(plan.first(shape.n_experts), n_valid as u32);
    for (pair, id) in picks.ids.iter().enumerate() {
        if *id >= shape.n_experts {
            assert_eq!(plan.position(pair as u32), None, "{what}: pair {pair} has no position");
        }
    }
}

/// Builds the plan of `picks` on `device` and returns its bytes.
fn build_plan(gpu: &Gpu, shape: &ExpertShape, picks: &Picks, n_rows: u32, tile: u32) -> Vec<u8> {
    let Gpu { device, rows, .. } = gpu;
    let stream = Stream::new(device).unwrap();
    let record = picks.record();
    let record_buf = DeviceBuffer::new(device, record.len() as u64).unwrap();
    record_buf.write(0, &record).unwrap();
    let bytes = shape.rows_plan_bytes(n_rows, tile);
    let plan = DeviceBuffer::new(device, bytes).unwrap();
    // Garbage the plan must not depend on.
    plan.write(0, &vec![0xA5u8; bytes as usize]).unwrap();
    // SAFETY: the buffers were sized for this shape and number of rows.
    unsafe {
        rows.plan_rows(&stream, shape, n_rows, tile, record_buf.ptr(), plan.ptr(), 7).unwrap()
    };
    stream.synchronize().unwrap();
    let mut out = vec![0u8; bytes as usize];
    plan.read(0, &mut out).unwrap();
    out
}

#[test]
fn the_plan_sorts_pairs_by_expert_and_cuts_items() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x2545f4914f6cdd1d);
    // (experts, picks, rows, pattern): pairs up to 1024 take one block, more take three
    // launches.
    let cases = [
        (96u32, 4u32, 1u32, Pattern::Random),
        (96, 4, 5, Pattern::OneExpertTakesEveryRow),
        (96, 4, 24, Pattern::EveryRowDifferent),
        (96, 4, 100, Pattern::Skewed),
        (96, 4, 256, Pattern::Random),
        (512, 10, 102, Pattern::Random),
        (512, 10, 103, Pattern::Random),
        (512, 10, 700, Pattern::Skewed),
        (512, 10, 1500, Pattern::OneExpertTakesEveryRow),
        (1024, 16, 300, Pattern::Random),
        (7, 3, 400, Pattern::Random),
    ];
    for gpu in gpus {
        for (n_experts, top_k, n_rows, pattern) in &cases {
            let shape = ExpertShape {
                n_embd: 512,
                n_ff: 128,
                n_experts: *n_experts,
                top_k: *top_k,
                gate_ty: GgmlType::IQ2_S,
                down_ty: GgmlType::Q2_0,
                form: ExpertForm::PLAIN,
            };
            let picks = picks(pattern, &shape, *n_rows, &mut rng);
            for tile in ROWS_TILES {
                let bytes = build_plan(gpu, &shape, &picks, *n_rows, tile);
                let plan = RowsPlan::parse(&bytes, &shape, *n_rows, tile).unwrap();
                assert_eq!(plan.token(), 7);
                assert_eq!(plan.missing_pairs(), 0);
                let what =
                    format!("{n_experts} experts, {top_k} picks, {n_rows} rows, tile {tile}");
                check_plan(&shape, &picks, &plan, tile, &what);
            }
        }
    }
}

#[test]
fn the_plan_drops_ids_out_of_range() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(99);
    for gpu in gpus {
        // 20 rows and 2000 rows: one block and several.
        for n_rows in [20u32, 700] {
            let shape = ExpertShape {
                n_embd: 512,
                n_ff: 128,
                n_experts: 50,
                top_k: 3,
                gate_ty: GgmlType::IQ2_XXS,
                down_ty: GgmlType::Q2_0,
                form: ExpertForm::PLAIN,
            };
            let mut picks = picks(&Pattern::Random, &shape, n_rows, &mut rng);
            for (i, id) in picks.ids.iter_mut().enumerate() {
                if i % 7 == 3 {
                    *id = [50, 51, 1000, u32::MAX][i % 4];
                }
            }
            let bytes = build_plan(gpu, &shape, &picks, n_rows, 16);
            let plan = RowsPlan::parse(&bytes, &shape, n_rows, 16).unwrap();
            check_plan(&shape, &picks, &plan, 16, "ids out of range");
        }
    }
}

// ---------------------------------------------------------------------------
// The products.

/// The exact result for the rows: for each pair `w * down(silu(gate x) * up x)` summed
/// per row in f64, and each pair's hidden values.
struct Exact {
    out: Vec<f64>,
    /// `hidden[pair]`: the n_ff values `silu(gate x) * (up x)`.
    hidden: Vec<Vec<f64>>,
}

/// The activations beside SwiGLU, with the bounds of the models that have them and with bounds
/// that nearly every value meets.
fn activations_of_models() -> [Activation; 4] {
    [
        Activation::SwiGlu { clamp: Some(10.0) },
        Activation::SwiGlu { clamp: Some(0.5) },
        Activation::SquaredRelu { bound: 16.0 },
        Activation::SquaredRelu { bound: 1.0 },
    ]
}

/// Whether `activation` has so tight a clamp that every hidden value is small, the ones whose
/// product was large too: the rounding of the activations, which turns some near zero, weighs more
/// then.
fn clamps_tight(activation: Activation) -> bool {
    matches!(activation, Activation::SwiGlu { clamp: Some(clamp) } if clamp < 1.0)
}

fn dequantized(ty: GgmlType, bytes: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    ares_quant::dequantize(ty, bytes, &mut out).unwrap();
    out
}

fn exact(
    layer: &Layer<'_>,
    x: &[f32],
    picks: &Picks,
    n_rows: u32,
    present: &dyn Fn(u32) -> bool,
) -> Exact {
    let shape = &layer.shape;
    let (n, ff, k) = (shape.n_embd as usize, shape.n_ff as usize, shape.top_k as usize);
    let rows = shape.pair_rows() as usize;
    let mut cache: std::collections::BTreeMap<u32, [Vec<f32>; 3]> = Default::default();
    let mut out = vec![0.0f64; n_rows as usize * n];
    let mut hidden = vec![vec![0.0f64; ff]; n_rows as usize * k];
    for row in 0..n_rows as usize {
        let xr = &x[row * n..(row + 1) * n];
        for j in 0..k {
            let pair = row * k + j;
            let e = picks.ids[pair];
            if e >= shape.n_experts || !present(e) {
                continue;
            }
            let [gate, up, down] = cache.entry(e).or_insert_with(|| {
                let [g, u, d] = (layer.expert)(e);
                [
                    dequantized(shape.gate_ty, &g, rows * n),
                    dequantized(shape.gate_ty, &u, rows * n),
                    dequantized(shape.down_ty, &d, n * ff),
                ]
            });
            let dot = |m: &[f32], len: usize, i: usize, v: &[f64]| -> f64 {
                m[i * len..(i + 1) * len].iter().zip(v).map(|(w, v)| f64::from(*w) * v).sum()
            };
            let xd: Vec<f64> = xr.iter().map(|v| f64::from(*v)).collect();
            let of = |m: &[f32]| -> Vec<f64> { (0..rows).map(|i| dot(m, n, i, &xd)).collect() };
            let h = shape.form.activation.hidden(&of(gate), &of(up));
            let weight = f64::from(picks.weights[pair]);
            for o in 0..n {
                out[row * n + o] += weight * dot(down, ff, o, &h);
            }
            hidden[pair] = h;
        }
    }
    Exact { out, hidden }
}

/// What a run left on the device.
struct Run {
    out: Vec<f32>,
    hidden: Vec<u8>,
    plan: Vec<u8>,
}

/// Runs the layer's experts for `x` and `picks` on `device`; `present` says which
/// experts have an address.
#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    layer: &Layer<'_>,
    x: &[f32],
    picks: &Picks,
    n_rows: u32,
    tile: u32,
    present: &dyn Fn(u32) -> bool,
) -> Run {
    run_rounds(gpu, layer, x, picks, n_rows, tile, &[present], None, None)
}

/// Sums computed elsewhere (as the CPU's of a layer are) for rows `first..` of a run,
/// added to the rows' sums before round `before` (the number of rounds: after the last).
struct Extra<'a> {
    before: usize,
    first: u32,
    sums: &'a [f32],
}

/// Runs the layer's experts as [`run`] does, in one call of the kernels per entry of
/// `rounds`, each with the addresses of the present experts it says, in that order on one
/// plan, as the rounds of a layer of a wide step do; `extra` is added to the rows' sums
/// between them, and `factors` are the factors of the experts' matrices (`None`: none).
#[allow(clippy::too_many_arguments)]
fn run_rounds(
    gpu: &Gpu,
    layer: &Layer<'_>,
    x: &[f32],
    picks: &Picks,
    n_rows: u32,
    tile: u32,
    rounds: &[&dyn Fn(u32) -> bool],
    extra: Option<Extra<'_>>,
    factors: Option<&[[f32; 4]]>,
) -> Run {
    let present = |e: u32| rounds.iter().any(|r| r(e));
    let shape = &layer.shape;
    let Gpu { device, kernels, rows } = gpu;
    let stream = Stream::new(device).unwrap();
    let n = shape.n_embd as usize;

    // The experts that are present, in scrambled slots of a pool.
    let slot_bytes = shape.slot_bytes().unwrap();
    let n_slots = u64::from(shape.n_experts) + 3;
    let pool = DeviceBuffer::new(device, n_slots * slot_bytes).unwrap();
    // What a slot that no expert was put in holds: bytes that would give some output if
    // a kernel read them.
    pool.write(0, &vec![0x5Au8; (n_slots * slot_bytes) as usize]).unwrap();
    let mut slots: Vec<u64> = (0..n_slots).collect();
    let mut shuffle = Rng(0x1234_5678_9abc_def1 ^ u64::from(shape.n_experts));
    for i in (1..slots.len()).rev() {
        slots.swap(i, below(&mut shuffle, i as u32 + 1) as usize);
    }
    let mut addresses = vec![0u64; shape.n_experts as usize];
    for e in 0..shape.n_experts {
        if !present(e) {
            continue;
        }
        let [gate, up, down] = (layer.expert)(e);
        let base = slots[e as usize] * slot_bytes;
        pool.write(base, &gate).unwrap();
        pool.write(base + shape.up_offset().unwrap(), &up).unwrap();
        pool.write(base + shape.down_offset().unwrap(), &down).unwrap();
        addresses[e as usize] = pool.ptr().as_raw() + base;
    }
    // A table per round, with the addresses of its experts only.
    let tables: Vec<DeviceBuffer> = rounds
        .iter()
        .map(|round| {
            let table = DeviceBuffer::new(device, 8 * u64::from(shape.n_experts)).unwrap();
            let bytes: Vec<u8> = (0..shape.n_experts)
                .flat_map(|e| if round(e) { addresses[e as usize] } else { 0 }.to_le_bytes())
                .collect();
            table.write(0, &bytes).unwrap();
            table
        })
        .collect();
    // The factors of the experts' matrices, where the caller gives them.
    let factor_buf = factors.map(|factors| {
        assert_eq!(factors.len(), shape.n_experts as usize, "a factor entry an expert");
        let buffer = DeviceBuffer::new(device, 16 * u64::from(shape.n_experts)).unwrap();
        let bytes: Vec<u8> = factors.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        buffer.write(0, &bytes).unwrap();
        buffer
    });

    let x_buf = DeviceBuffer::new(device, 4 * x.len() as u64).unwrap();
    x_buf.write(0, &f32_bytes(x)).unwrap();
    let act_bytes = Kernels::prefill_activation_bytes(PrefillPath::F16, shape.n_embd, n_rows);
    assert_eq!(act_bytes, shape.rows_activation_bytes(n_rows));
    let act = DeviceBuffer::new(device, act_bytes).unwrap();
    let record = picks.record();
    let record_buf = DeviceBuffer::new(device, record.len() as u64).unwrap();
    record_buf.write(0, &record).unwrap();
    let plan_bytes = shape.rows_plan_bytes(n_rows, tile);
    let plan = DeviceBuffer::new(device, plan_bytes).unwrap();
    let hidden = DeviceBuffer::new(device, shape.rows_hidden_bytes(n_rows)).unwrap();
    hidden.write(0, &vec![0xC3u8; shape.rows_hidden_bytes(n_rows) as usize]).unwrap();
    let out = DeviceBuffer::new(device, 4 * u64::from(n_rows) * n as u64).unwrap();
    out.write(0, &vec![0u8; 4 * n_rows as usize * n]).unwrap();
    let sum = DeviceBuffer::new(device, shape.rows_sum_bytes(n_rows)).unwrap();
    // Not zero: the run clears it, as the first round of a layer does.
    sum.write(0, &vec![0x77u8; shape.rows_sum_bytes(n_rows) as usize]).unwrap();
    let extra_buf = extra.as_ref().map(|e| {
        assert!(
            e.sums.len().is_multiple_of(n)
                && e.first as usize + e.sums.len() / n <= n_rows as usize
        );
        let buf = DeviceBuffer::new(device, 4 * e.sums.len() as u64).unwrap();
        buf.write(0, &f32_bytes(e.sums)).unwrap();
        buf
    });
    let factors = act.ptr().offset(shape.rows_activation_scales_offset(n_rows));

    // SAFETY: every buffer was sized for this shape, number of rows and tile; the
    // tables name slots of the pool that hold the experts.
    unsafe {
        kernels
            .prepare_prefill_activations(
                &stream,
                PrefillPath::F16,
                x_buf.ptr(),
                act.ptr(),
                shape.n_embd,
                n_rows,
            )
            .unwrap();
        rows.plan_rows(&stream, shape, n_rows, tile, record_buf.ptr(), plan.ptr(), 1).unwrap();
        stream.fill(sum.ptr(), 0, sum.len() as usize).unwrap();
        for at in 0..=rounds.len() {
            if let (Some(e), Some(buf)) = (&extra, &extra_buf)
                && e.before == at
            {
                let rows_of = (e.sums.len() / n) as u32;
                let to = sum.ptr().offset(u64::from(e.first) * n as u64 * 8);
                let factors = factors.offset(u64::from(e.first) * 4);
                rows.rows_sum_add(&stream, shape, rows_of, factors, to, buf.ptr()).unwrap();
            }
            let Some(table) = tables.get(at) else { break };
            let table = match &factor_buf {
                Some(buffer) => ExpertTable { at: table.ptr(), factors: buffer.ptr() },
                None => table.ptr().into(),
            };
            rows.rows_experts(
                &stream,
                shape,
                n_rows,
                tile,
                table,
                plan.ptr(),
                act.ptr(),
                hidden.ptr(),
                sum.ptr(),
            )
            .unwrap();
        }
        rows.rows_sum_fold(&stream, shape, n_rows, factors, out.ptr(), sum.ptr()).unwrap();
    }
    stream.synchronize().unwrap();
    let mut out_bytes = vec![0u8; 4 * n_rows as usize * n];
    out.read(0, &mut out_bytes).unwrap();
    let mut hidden_bytes = vec![0u8; shape.rows_hidden_bytes(n_rows) as usize];
    hidden.read(0, &mut hidden_bytes).unwrap();
    let mut plan_out = vec![0u8; plan_bytes as usize];
    plan.read(0, &mut plan_out).unwrap();
    Run { out: bytes_f32(&out_bytes), hidden: hidden_bytes, plan: plan_out }
}

/// The hidden values of the pair at sorted position `pos` as the device left them: f16 values in
/// the order of the matrix rows, an exponent (a signed byte) for each 16.
fn device_hidden(shape: &ExpertShape, n_rows: u32, run: &Run, pos: usize) -> Vec<f64> {
    let (ff, pairs) = (shape.n_ff as usize, (n_rows * shape.top_k) as usize);
    let exponents_at = (2 * ff * pairs).next_multiple_of(16);
    (0..ff)
        .map(|j| {
            let at = 2 * (pos * ff + j);
            let half = u16::from_le_bytes([run.hidden[at], run.hidden[at + 1]]);
            let exponent = run.hidden[exponents_at + pos * (ff / 16) + j / 16] as i8;
            f64::from(ares_quant::f16_to_f32(half)) * 2f64.powi(i32::from(exponent))
        })
        .collect()
}

struct Deviation {
    /// rms error of the output relative to the rms of the exact output.
    out: f64,
    /// The same for the hidden values.
    hidden: f64,
}

/// rms of the difference over the rms of the exact values.
fn relative_rms(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (got, want) in pairs {
        err += (got - want).powi(2);
        norm += want * want;
    }
    (err / norm.max(1e-30)).sqrt()
}

/// Runs a layer and checks it against the exact arithmetic. Returns the deviation.
#[allow(clippy::too_many_arguments)]
fn check_layer(
    gpu: &Gpu,
    layer: &Layer<'_>,
    x: &[f32],
    picks: &Picks,
    n_rows: u32,
    tile: u32,
    present: &dyn Fn(u32) -> bool,
) -> Deviation {
    let exact = exact(layer, x, picks, n_rows, present);
    check_layer_against(gpu, layer, x, picks, n_rows, tile, present, &exact)
}

/// [`check_layer`] against an exact result the caller has (the same on every device).
#[allow(clippy::too_many_arguments)]
fn check_layer_against(
    gpu: &Gpu,
    layer: &Layer<'_>,
    x: &[f32],
    picks: &Picks,
    n_rows: u32,
    tile: u32,
    present: &dyn Fn(u32) -> bool,
    exact: &Exact,
) -> Deviation {
    let shape = &layer.shape;
    let run = run(gpu, layer, x, picks, n_rows, tile, present);
    let plan = RowsPlan::parse(&run.plan, shape, n_rows, tile).expect("a plan");
    let out = relative_rms(run.out.iter().zip(&exact.out).map(|(g, e)| (f64::from(*g), *e)));

    // The hidden values of the pairs whose expert was present.
    let mut hidden_pairs = Vec::new();
    for (pair, id) in picks.ids.iter().enumerate() {
        if *id >= shape.n_experts || !present(*id) {
            continue;
        }
        let pos = plan.position(pair as u32).unwrap() as usize;
        let got = device_hidden(shape, n_rows, &run, pos);
        hidden_pairs.extend(got.into_iter().zip(exact.hidden[pair].iter().copied()));
    }
    let dev = Deviation { out, hidden: relative_rms(hidden_pairs.into_iter()) };
    eprintln!(
        "{} on {}: {n_rows} rows, tile {tile}: hidden {:.2e}, output {:.2e} rms",
        layer.name,
        gpu.device.info().name,
        dev.hidden,
        dev.out
    );
    dev
}

fn activations(rng: &mut Rng, n_rows: u32, n: u32) -> Vec<f32> {
    (0..n_rows * n).map(|_| rng.activation()).collect()
}

/// On a device whose decode kernels run in narrow warps the experts of quantized types take their
/// integer products once [`ExpertRowKernels::prepare`] has measured them: against the exact result,
/// within the error of 8-bit activations, on every tile, with experts missing in a first round.
#[test]
fn experts_on_integer_products_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    for gpu in gpus.iter().filter(|gpu| gpu.device.runs_narrow_warps()) {
        // Kernels of its own: the measurement is theirs, and the other tests keep the tiles.
        let own = Gpu {
            device: gpu.device.clone(),
            kernels: gpu.kernels.clone(),
            rows: ExpertRowKernels::load(&gpu.kernels).unwrap(),
        };
        let quantized: Vec<GgmlType> = ExpertShape::types().filter(|t| t.is_quantized()).collect();
        let mut ran = 0;
        // Every type with SwiGLU, and with one of the other activations.
        let runs = quantized.iter().enumerate().flat_map(|(i, ty)| {
            [Activation::PLAIN, activations_of_models()[i % 4]].map(|act| (i, ty, act))
        });
        for (i, ty, activation) in runs {
            let down_ty = quantized[(i + 5) % quantized.len()];
            let layer = synthetic_layer_in(*ty, down_ty, activation, 24, 8, 900 + i as u64);
            own.rows.prepare(&[layer.shape]).unwrap();
            let mut rng = Rng(0x51de_cafe_f00d_0100 + i as u64);
            for (n_rows, tile, pattern) in [
                (1u32, 8u32, Pattern::Random),
                (9, 16, Pattern::OneExpertTakesEveryRow),
                (30, 32, Pattern::EveryRowDifferent),
                (70, 64, Pattern::Skewed),
            ] {
                if !own.rows.runs_int8(&layer.shape, n_rows) {
                    eprintln!("{}: on the tiles", layer.name);
                    continue;
                }
                ran += 1;
                let x = activations(&mut rng, n_rows, layer.shape.n_embd);
                let picks = picks(&pattern, &layer.shape, n_rows, &mut rng);
                let exact = exact(&layer, &x, &picks, n_rows, &|_| true);
                let odd = |e: u32| !e.is_multiple_of(2);
                let even = |e: u32| e.is_multiple_of(2);
                for rounds in [&[&(|_| true) as &dyn Fn(u32) -> bool][..], &[&odd, &even]] {
                    let run =
                        run_rounds(&own, &layer, &x, &picks, n_rows, tile, rounds, None, None);
                    let off = relative_rms(
                        run.out.iter().zip(&exact.out).map(|(g, e)| (f64::from(*g), *e)),
                    );
                    eprintln!("{}: {n_rows} rows, tile {tile}: output {off:.2e} rms", layer.name);
                    // The decode kernels, which round the rows to 8 bits too, are as far off under
                    // the tight clamp: 15 %. Without it the outputs would be others altogether.
                    // A square doubles what a value is off by.
                    let bound = match activation {
                        _ if clamps_tight(activation) => 0.25,
                        Activation::SquaredRelu { .. } => 6e-2,
                        Activation::SwiGlu { .. } => 3e-2,
                    };
                    assert!(off <= bound, "{}: {n_rows} rows, tile {tile}: {off}", layer.name);
                }
            }
        }
        assert!(ran > 0, "{}: no type took the integer products", own.device.info().name);
    }
}

/// The factors of the experts multiply their outputs in steps of many rows, before and after
/// the narrow-warp kernels measure their integer products. The gate's factor is inside the
/// silu, so the reference is a run without factors on the inputs scaled by the gate's factor,
/// its outputs multiplied by the down's over it. Experts without a gate have up's factor in both
/// places: inside their activation, and only the down's is left outside. The fourth value is not
/// read: a NaN, so a kernel that reads it shows.
#[test]
fn the_factors_of_the_experts_multiply_their_outputs_in_steps_of_many_rows() {
    factors_multiply(Activation::PLAIN);
    factors_multiply(Activation::SquaredRelu { bound: 1.0 });
}

fn factors_multiply(activation: Activation) {
    let Some(gpus) = gpus() else { return };
    let layer = synthetic_layer_in(GgmlType::NVFP4, GgmlType::NVFP4, activation, 24, 8, 77);
    let shape = &layer.shape;
    let gated = activation.has_gate();
    let f = 1.0f32 / 8.0;
    let d = 1.0f32 / 4.0;
    let factors: Vec<[f32; 4]> = (0..shape.n_experts)
        .map(|e| {
            let g = 2f32.powi(e as i32 % 3 - 1);
            if gated { [f, g, d / g, f32::NAN] } else { [f, f, d, f32::NAN] }
        })
        .collect();
    // What the outputs of the run without factors are multiplied by.
    let outside = if gated { d / f } else { d };
    let steps = [(9u32, 16u32), (30, 32), (70, 64)];
    for gpu in gpus {
        let own = Gpu {
            device: gpu.device.clone(),
            kernels: gpu.kernels.clone(),
            rows: ExpertRowKernels::load(&gpu.kernels).unwrap(),
        };
        let mut rng = Rng(0xfeed_cafe_1234_5678);
        let cases: Vec<(u32, u32, Vec<f32>, Picks)> = steps
            .iter()
            .map(|&(n_rows, tile)| {
                let x = activations(&mut rng, n_rows, shape.n_embd);
                let picks = picks(&Pattern::Random, shape, n_rows, &mut rng);
                (n_rows, tile, x, picks)
            })
            .collect();
        let all = |_: u32| true;
        let check = |when: &str| {
            let rounds: &[&dyn Fn(u32) -> bool] = &[&all];
            for (n_rows, tile, x, picks) in &cases {
                let scaled: Vec<f32> = x.iter().map(|v| v * f).collect();
                let plain =
                    run_rounds(&own, &layer, &scaled, picks, *n_rows, *tile, rounds, None, None);
                let with = run_rounds(
                    &own,
                    &layer,
                    x,
                    picks,
                    *n_rows,
                    *tile,
                    rounds,
                    None,
                    Some(&factors),
                );
                let dev = relative_rms(
                    with.out
                        .iter()
                        .zip(&plain.out)
                        .map(|(g, p)| (f64::from(*g), f64::from(*p) * f64::from(outside))),
                );
                assert!(
                    dev <= 1e-5,
                    "{} {when}: {activation:?}, {n_rows} rows, tile {tile}: off by {dev}",
                    own.device.info().name
                );
            }
        };
        check("before prepare");
        own.rows.prepare(&[layer.shape]).unwrap();
        if own.device.runs_narrow_warps() {
            for (n_rows, _, _, _) in &cases {
                assert!(
                    own.rows.runs_int8(shape, *n_rows),
                    "{}: {n_rows} rows do not take the integer products",
                    own.device.info().name
                );
            }
        }
        check("after prepare");
    }
}

#[test]
fn experts_match_the_reference_on_generated_blocks() {
    let Some(gpus) = gpus() else { return };
    for (i, gate_ty) in
        [GgmlType::IQ2_S, GgmlType::IQ2_XXS, GgmlType::IQ1_M].into_iter().enumerate()
    {
        let layer = synthetic_layer(gate_ty, 40, 4, 100 + i as u64);
        let mut rng = Rng(0x9e3779b97f4a7c15 + i as u64);
        let n = layer.shape.n_embd;
        for (n_rows, tile, pattern) in [
            (1u32, 8u32, Pattern::Random),
            (3, 8, Pattern::Random),
            (9, 16, Pattern::OneExpertTakesEveryRow),
            (30, 32, Pattern::EveryRowDifferent),
            (100, 64, Pattern::Skewed),
            (100, 8, Pattern::Random),
        ] {
            let x = activations(&mut rng, n_rows, n);
            let picks = picks(&pattern, &layer.shape, n_rows, &mut rng);
            for gpu in gpus {
                let dev = check_layer(gpu, &layer, &x, &picks, n_rows, tile, &|_| true);
                assert!(dev.hidden <= 2e-3, "hidden values off by {}", dev.hidden);
                assert!(dev.out <= 2e-3, "output off by {}", dev.out);
            }
        }
    }
}

/// Every weight type as the type of gate and up (with down as Q2_0) and as the type of
/// down (with gate and up as IQ2_S), and a few pairs of other types, on every tile:
/// against the exact result, within the bound of the types the kernels were
/// written for.
#[test]
fn experts_of_every_weight_type_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let mut pairs: Vec<(GgmlType, GgmlType)> = Vec::new();
    for ty in ExpertShape::types() {
        pairs.push((ty, GgmlType::Q2_0));
        pairs.push((GgmlType::IQ2_S, ty));
    }
    pairs.extend([
        (GgmlType::Q4_K, GgmlType::Q5_K),
        (GgmlType::F16, GgmlType::BF16),
        (GgmlType::Q8_0, GgmlType::Q6_K),
        (GgmlType::TQ1_0, GgmlType::IQ1_S),
    ]);
    let steps = [
        (1u32, 8u32, Pattern::Random),
        (9, 16, Pattern::OneExpertTakesEveryRow),
        (30, 32, Pattern::EveryRowDifferent),
        (70, 64, Pattern::Skewed),
    ];
    for (i, (gate_ty, down_ty)) in pairs.into_iter().enumerate() {
        let layer = synthetic_layer_of(gate_ty, down_ty, 24, 4, 500 + i as u64);
        check_layer_of_types(gpus, &layer, 0x9e3779b97f4a7c15 + i as u64, &steps);
    }
}

/// Every activation behind the products of every weight type, on every tile. The down product does
/// not see the activation, and every type is tested as down with the plain one above.
#[test]
fn experts_of_every_activation_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let steps = [
        (1u32, 8u32, Pattern::Random),
        (9, 16, Pattern::OneExpertTakesEveryRow),
        (30, 32, Pattern::EveryRowDifferent),
        (70, 64, Pattern::Skewed),
    ];
    for activation in activations_of_models() {
        for (i, pair_ty) in ExpertShape::types().enumerate() {
            let layer =
                synthetic_layer_in(pair_ty, GgmlType::Q8_0, activation, 24, 4, 900 + i as u64);
            check_layer_of_types(gpus, &layer, 0x2545f4914f6cdd1d + i as u64, &steps);
        }
    }
}

/// Runs `layer` with each of `steps` (rows, tile, picks) on every device and holds the
/// hidden values and the output to the bound of the types the kernels were written for.
fn check_layer_of_types(gpus: &[Gpu], layer: &Layer<'_>, seed: u64, steps: &[(u32, u32, Pattern)]) {
    layer.shape.check_rows().expect("a shape the kernels take");
    let mut rng = Rng(seed);
    let n = layer.shape.n_embd;
    let mut worst = (0.0f64, 0.0f64);
    for (n_rows, tile, pattern) in steps {
        let (n_rows, tile) = (*n_rows, *tile);
        let x = activations(&mut rng, n_rows, n);
        let picks = picks(pattern, &layer.shape, n_rows, &mut rng);
        let exact = exact(layer, &x, &picks, n_rows, &|_| true);
        for gpu in gpus {
            let dev = check_layer_against(gpu, layer, &x, &picks, n_rows, tile, &|_| true, &exact);
            // A comparison with what is not a number is false either way: say so first.
            assert!(
                dev.hidden.is_finite() && dev.out.is_finite(),
                "{}: {n_rows} rows, tile {tile}: not a number",
                layer.name
            );
            let bound = if clamps_tight(layer.shape.form.activation) { 1.2e-2 } else { 2e-3 };
            assert!(dev.hidden <= bound, "{}: hidden values off by {}", layer.name, dev.hidden);
            assert!(dev.out <= bound, "{}: output off by {}", layer.name, dev.out);
            worst = (worst.0.max(dev.hidden), worst.1.max(dev.out));
        }
    }
    eprintln!("ERR {}: hidden {:.2e}, output {:.2e}", layer.name, worst.0, worst.1);
}

/// The widths of an expert of the model the kernels were written for: rows of 2560 values
/// for gate and up, and of 640 for down, or 768 for a type of down whose blocks of 256
/// values do not divide 640.
fn wide_shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
    let n_ff = if 640 % down_ty.block_values() == 0 { 640 } else { 768 };
    ExpertShape {
        n_embd: 2560,
        n_ff,
        n_experts: 8,
        top_k: 2,
        gate_ty,
        down_ty,
        form: ExpertForm::PLAIN,
    }
}

/// The steps of the tests at real widths: every tile, an expert with more pairs than the
/// largest tile holds.
fn wide_steps() -> [(u32, u32, Pattern); 4] {
    [
        (1, 8, Pattern::Random),
        (9, 16, Pattern::OneExpertTakesEveryRow),
        (17, 32, Pattern::Skewed),
        (65, 64, Pattern::OneExpertTakesEveryRow),
    ]
}

/// Mistral 5 Nano's widths: 768 values in, 4096 inside, MXFP4 without a gate behind a squared
/// ReLU, and a router that reads 3072 values.
fn mistral_shape() -> ExpertShape {
    ExpertShape {
        n_embd: 768,
        n_ff: 4096,
        n_experts: 12,
        top_k: 4,
        gate_ty: GgmlType::MXFP4,
        down_ty: GgmlType::MXFP4,
        form: ExpertForm {
            router: RouterForm {
                score: Score::Sigmoid,
                bias_on: BiasOn::Score,
                scale: 3.16,
                floor: 1e-20,
            },
            activation: Activation::SquaredRelu { bound: 16.0 },
            router_width: Some(3072),
        },
    }
}

/// Mistral 5 Nano's widths on every tile, with many rows.
#[test]
fn experts_of_mistrals_widths_match_the_reference_at_many_rows() {
    let Some(gpus) = gpus() else { return };
    let name = "Mistral's widths".into();
    let layer = layer_of(name, mistral_shape(), 911, &mut random_blocks_of_one_size);
    check_layer_of_types(gpus, &layer, 0x4d69_7374_7261_6c00, &wide_steps());
}

/// Every weight type at the widths of a real expert, as the type of gate and up and as the
/// type of down: rows of 20 steps of the gate and up kernel and 10 or 12 of the down
/// kernel, and row lengths in bytes that are not multiples of 16 for most types.
#[test]
fn experts_of_every_weight_type_match_the_reference_at_real_widths() {
    let Some(gpus) = gpus() else { return };
    for (i, ty) in ExpertShape::types().enumerate() {
        for (gate_ty, down_ty) in [(ty, GgmlType::Q2_0), (GgmlType::IQ2_S, ty)] {
            let shape = wide_shape(gate_ty, down_ty);
            let name = format!("{gate_ty} and {down_ty}, {} x {}", shape.n_embd, shape.n_ff);
            let layer = layer_of(name, shape, 700 + i as u64, &mut random_blocks_of_one_size);
            check_layer_of_types(gpus, &layer, 0x2545f4914f6cdd1d + i as u64, &wide_steps());
        }
    }
}

/// `ARES_TEST_GGUF=<any model file>`: the blocks of the file's tensors as experts. Every
/// weight type the file has is once the type of gate and up and once the type of down, at
/// the widths of a real expert, with the blocks of its largest tensor of that type as the
/// matrices (what a quantizer writes: the scales, the codes and their statistics, which
/// generated blocks do not have).
#[test]
fn experts_of_the_blocks_of_real_tensors_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let Some(path) = std::env::var_os("ARES_TEST_GGUF") else {
        eprintln!("skipped: set ARES_TEST_GGUF=<model.gguf> to check blocks of real tensors");
        return;
    };
    let gguf = ares_gguf::Gguf::open(&path).unwrap();
    for (i, (ty, data)) in real_blocks(&gguf).into_iter().enumerate() {
        for (gate_ty, down_ty) in [(ty, GgmlType::Q2_0), (GgmlType::IQ2_S, ty)] {
            let shape = wide_shape(gate_ty, down_ty);
            let name = format!("real blocks of {ty} as {gate_ty} and {down_ty}");
            let layer = layer_of(name, shape, 900 + i as u64, &mut blocks_of(ty, data));
            check_layer_of_types(gpus, &layer, 0x853c49e6748fea9b + i as u64, &wide_steps());
        }
    }
}

#[test]
fn missing_experts_are_reported_and_not_read() {
    let Some(gpus) = gpus() else { return };
    let layer = synthetic_layer(GgmlType::IQ2_S, 40, 4, 7);
    let shape = &layer.shape;
    let mut rng = Rng(77);
    // Every third expert has no address.
    let present = |e: u32| !e.is_multiple_of(3);
    for (n_rows, tile) in [(1u32, 8u32), (10, 16), (150, 64)] {
        let x = activations(&mut rng, n_rows, shape.n_embd);
        let picks = picks(&Pattern::Random, shape, n_rows, &mut rng);
        let missing_pairs = picks.ids.iter().filter(|e| !present(**e)).count() as u32;
        assert!(missing_pairs > 0);
        for gpu in gpus {
            let dev = check_layer(gpu, &layer, &x, &picks, n_rows, tile, &present);
            assert!(dev.out <= 2e-3, "the output of the present experts is off by {}", dev.out);
            assert!(dev.hidden <= 2e-3);
            let run = run(gpu, &layer, &x, &picks, n_rows, tile, &present);
            let plan = RowsPlan::parse(&run.plan, shape, n_rows, tile).unwrap();
            assert_eq!(plan.missing_pairs(), missing_pairs);
            for e in 0..shape.n_experts {
                let picked = picks.ids.contains(&e);
                assert_eq!(plan.was_missing(e), picked && !present(e), "expert {e}");
            }
        }
    }
}

/// The hidden values of a row are the same bits alone, in a batch and in another place of
/// a batch; its output is the same sum up to the order the atomic adds of its picks took.
#[test]
fn a_row_gets_the_same_hidden_values_alone_and_in_a_batch() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_S, GgmlType::IQ2_XXS, GgmlType::IQ1_M] {
        let layer = synthetic_layer(gate_ty, 40, 4, 21);
        let shape = &layer.shape;
        let n = shape.n_embd as usize;
        let mut rng = Rng(99);
        let n_rows = 70u32;
        let x = activations(&mut rng, n_rows, shape.n_embd);
        let all = picks(&Pattern::Skewed, shape, n_rows, &mut rng);
        let k = shape.top_k as usize;
        // The hidden values of the picks of `row` of a run, and its output.
        let row_of = |run: &Run, picks: &Picks, rows: u32, tile: u32, row: usize| {
            let plan = RowsPlan::parse(&run.plan, shape, rows, tile).unwrap();
            let hidden: Vec<Vec<f64>> = (row * k..(row + 1) * k)
                .map(|pair| {
                    let pos = plan.position(pair as u32).unwrap() as usize;
                    device_hidden(shape, rows, run, pos)
                })
                .collect();
            assert_eq!(picks.ids.len(), rows as usize * k);
            (hidden, run.out[row * n..(row + 1) * n].to_vec())
        };
        let same_sum = |a: &[f32], b: &[f32], what: &str| {
            let off = relative_rms(a.iter().zip(b).map(|(a, b)| (f64::from(*a), f64::from(*b))));
            assert!(off <= 1e-5, "{gate_ty}: {what}: the outputs differ by {off}");
        };
        for gpu in gpus {
            let batch = run(gpu, &layer, &x, &all, n_rows, 64, &|_| true);
            for row in [0usize, 3, 31, 69] {
                let one = Picks {
                    ids: all.ids[row * k..(row + 1) * k].to_vec(),
                    weights: all.weights[row * k..(row + 1) * k].to_vec(),
                };
                let alone = run(gpu, &layer, &x[row * n..(row + 1) * n], &one, 1, 8, &|_| true);
                let (hidden_alone, out_alone) = row_of(&alone, &one, 1, 8, 0);
                let (hidden_batch, out_batch) = row_of(&batch, &all, n_rows, 64, row);
                assert_eq!(hidden_alone, hidden_batch, "{gate_ty}: row {row}");
                same_sum(&out_alone, &out_batch, &format!("row {row}"));
            }
            // The rows in another order give each row the same hidden values.
            let order: Vec<usize> = (0..n_rows as usize).rev().collect();
            let xr: Vec<f32> = order.iter().flat_map(|r| x[r * n..(r + 1) * n].to_vec()).collect();
            let shuffled = Picks {
                ids: order.iter().flat_map(|r| all.ids[r * k..(r + 1) * k].to_vec()).collect(),
                weights: order
                    .iter()
                    .flat_map(|r| all.weights[r * k..(r + 1) * k].to_vec())
                    .collect(),
            };
            let reversed = run(gpu, &layer, &xr, &shuffled, n_rows, 32, &|_| true);
            for (i, r) in order.iter().enumerate() {
                let (hidden_moved, out_moved) = row_of(&reversed, &shuffled, n_rows, 32, i);
                let (hidden_batch, out_batch) = row_of(&batch, &all, n_rows, 64, *r);
                assert_eq!(hidden_moved, hidden_batch, "{gate_ty}: row {r} in another place");
                same_sum(&out_moved, &out_batch, &format!("row {r} in another place"));
            }
        }
    }
}

#[test]
fn rows_of_any_magnitude_keep_their_precision() {
    let Some(gpus) = gpus() else { return };
    let layer = synthetic_layer(GgmlType::IQ2_XXS, 40, 4, 5);
    let shape = &layer.shape;
    let n = shape.n_embd as usize;
    let mut rng = Rng(3);
    let n_rows = 12u32;
    let mut x = activations(&mut rng, n_rows, shape.n_embd);
    for (row, factor) in [1e-4f32, 1e-2, 1.0, 1e2, 1e4, 1e5].iter().cycle().take(12).enumerate() {
        x[row * n..(row + 1) * n].iter_mut().for_each(|v| *v *= factor);
    }
    let picks = picks(&Pattern::Random, shape, n_rows, &mut rng);
    for gpu in gpus {
        let run = run(gpu, &layer, &x, &picks, n_rows, 16, &|_| true);
        let exact = exact(&layer, &x, &picks, n_rows, &|_| true);
        for row in 0..n_rows as usize {
            let dev = relative_rms(
                run.out[row * n..(row + 1) * n]
                    .iter()
                    .zip(&exact.out[row * n..(row + 1) * n])
                    .map(|(g, e)| (f64::from(*g), *e)),
            );
            assert!(dev <= 2e-3, "row {row}: off by {dev}");
        }
    }
}

/// Sixteen hidden values in a row that are all zero (their rows of gate are zero) take no
/// precision from the others of their pair, however small those are. The blocks of a pair are
/// brought to its largest exponent, and a block of zeros has the lowest there is: with an exponent
/// of 0 it pushed the values of a row of small activations to the bottom of an f16, and an
/// expert's output was lost (hidden values of about 2^-28).
#[test]
fn a_block_of_zeros_takes_no_precision_from_small_values() {
    let Some(gpus) = gpus() else { return };
    let shape = ExpertShape {
        n_embd: 512,
        n_ff: 128,
        n_experts: 6,
        top_k: 2,
        gate_ty: GgmlType::BF16,
        down_ty: GgmlType::BF16,
        form: ExpertForm::PLAIN,
    };
    let zeros = 32..48;
    let mut nth = 0;
    let layer = layer_of("a block of zeros".to_owned(), shape, 11, &mut |rng, _, values| {
        // Gate, up and down of an expert in turn.
        let gate = nth % 3 == 0;
        nth += 1;
        let zero = |i: usize| gate && zeros.contains(&(i / shape.n_embd as usize));
        (0..values)
            .flat_map(|i| {
                let v = 0.03 * rng.activation();
                let bits = if zero(i) { 0 } else { (v.to_bits() >> 16) as u16 };
                bits.to_le_bytes()
            })
            .collect()
    });
    let n = shape.n_embd as usize;
    let mut rng = Rng(17);
    let factors = [1.0f32, 1e-2, 1e-3, 1e-4, 1e-5];
    let n_rows = 4 * factors.len() as u32;
    let mut x = activations(&mut rng, n_rows, shape.n_embd);
    for (row, x) in x.chunks_exact_mut(n).enumerate() {
        x.iter_mut().for_each(|v| *v *= factors[row % factors.len()]);
    }
    let picks = picks(&Pattern::Random, &shape, n_rows, &mut rng);
    let exact = exact(&layer, &x, &picks, n_rows, &|_| true);
    for gpu in gpus {
        for tile in ROWS_TILES {
            let run = run(gpu, &layer, &x, &picks, n_rows, tile, &|_| true);
            for (row, factor) in (0..n_rows as usize).zip(factors.iter().cycle()) {
                let values = row * n..(row + 1) * n;
                let pairs = run.out[values.clone()].iter().zip(&exact.out[values]);
                let dev = relative_rms(pairs.map(|(g, e)| (f64::from(*g), *e)));
                let name = &gpu.device.info().name;
                eprintln!("{name}, tile {tile}, row {row} of activations of {factor}: {dev:.2e}");
                assert!(dev <= 2e-3, "{name}, tile {tile}, row {row} ({factor}): off by {dev}");
            }
        }
    }
}

/// The output of a row is the same bits however its experts were divided between rounds,
/// in whatever order the rounds ran and sums from elsewhere came, and run after run: the
/// experts of a layer of a wide step are computed in rounds as the host brings them and the
/// CPU's sums come when the CPU is done, and with f32 adds in the order of the schedule the
/// 35B's greedy reply to a long prompt changed from run to run (#362).
#[test]
fn a_rows_sum_is_the_same_bits_whatever_the_order_of_its_adds() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_S, GgmlType::IQ1_M] {
        let layer = synthetic_layer(gate_ty, 40, 8, 61);
        let shape = &layer.shape;
        let n = shape.n_embd as usize;
        let mut rng = Rng(0x5eed);
        let n_rows = 200u32;
        let mut x = activations(&mut rng, n_rows, shape.n_embd);
        // Rows of every size: the fixed point of a row's sum follows its activations.
        for (row, factor) in [1e-3f32, 1.0, 1e3].iter().cycle().take(n_rows as usize).enumerate() {
            x[row * n..(row + 1) * n].iter_mut().for_each(|v| *v *= factor);
        }
        // Every row picks expert 5: hundreds of adds to the same values in one item.
        let picks = picks(&Pattern::OneExpertTakesEveryRow, shape, n_rows, &mut rng);
        // What the CPU would add for rows 30 to 79, of the size of an expert's output.
        let first = 30u32;
        let cpu: Vec<f32> = (0..50 * n)
            .map(|i| {
                let row = first as usize + i / n;
                rng.activation()
                    * (x[row * n..(row + 1) * n].iter().fold(0f32, |m, v| m.max(v.abs()))).powi(2)
            })
            .collect();
        let bits = |run: &Run| run.out.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
        let all = |_: u32| true;
        let (a, b, c) = (|e: u32| e.is_multiple_of(3), |e: u32| e % 3 == 1, |e: u32| e % 3 == 2);
        let low = |e: u32| e < 6;
        let high = |e: u32| e >= 6;
        for gpu in gpus {
            let one = |rounds: &[&dyn Fn(u32) -> bool], before: usize| {
                let extra = Extra { before, first, sums: &cpu };
                bits(&run_rounds(gpu, &layer, &x, &picks, n_rows, 16, rounds, Some(extra), None))
            };
            let reference = one(&[&all], 1);
            for (what, run) in [
                ("again", one(&[&all], 1)),
                ("the CPU's sums first", one(&[&all], 0)),
                ("three rounds", one(&[&a, &b, &c], 3)),
                ("three rounds the other way", one(&[&c, &b, &a], 1)),
                ("two rounds", one(&[&high, &low], 2)),
                ("two rounds the other way", one(&[&low, &high], 0)),
            ] {
                let differ = reference.iter().zip(&run).filter(|(r, o)| r != o).count();
                assert_eq!(differ, 0, "{gate_ty}: {what}: {differ} of {} values differ", run.len());
            }
            // And the sum is the layer's, to within the precision of the kernels.
            let full = run(gpu, &layer, &x, &picks, n_rows, 16, &all);
            let exact = exact(&layer, &x, &picks, n_rows, &all);
            for row in 0..n_rows as usize {
                let dev = relative_rms(
                    full.out[row * n..(row + 1) * n]
                        .iter()
                        .zip(&exact.out[row * n..(row + 1) * n])
                        .map(|(g, e)| (f64::from(*g), *e)),
                );
                assert!(dev <= 2e-3, "{gate_ty}: row {row}: off by {dev}");
            }
        }
    }
}

#[test]
fn experts_on_real_tensors() {
    let Some(gpus) = gpus() else { return };
    let Some(path) = std::env::var_os("ARES_TEST_GGUF") else {
        eprintln!("skipped: set ARES_TEST_GGUF=<model.gguf> to check real expert tensors");
        return;
    };
    let gguf = ares_gguf::Gguf::open(&path).unwrap();
    let key = |name: &str| {
        gguf.metadata()
            .find(|(k, _)| k.ends_with(name))
            .and_then(|(_, v)| v.to_string().parse::<u32>().ok())
    };
    let (Some(n_experts), Some(top_k)) = (key(".expert_count"), key(".expert_used_count")) else {
        eprintln!("skipped: the model has no experts");
        return;
    };

    // One layer of each type gate and up have in the file.
    let mut layers: std::collections::BTreeMap<String, usize> = Default::default();
    for tensor in gguf.tensors() {
        let Some(rest) = tensor.name.strip_prefix("blk.") else { continue };
        let Some((index, suffix)) = rest.split_once('.') else { continue };
        if suffix == "ffn_gate_exps.weight" {
            layers.entry(tensor.ty.name().to_owned()).or_insert(index.parse().unwrap());
        }
    }
    let mut rng = Rng(0x853c49e6748fea9b);
    for index in layers.into_values() {
        let tensor = |suffix: &str| gguf.tensor(&format!("blk.{index}.{suffix}.weight")).unwrap();
        let (gate, up, down) =
            (tensor("ffn_gate_exps"), tensor("ffn_up_exps"), tensor("ffn_down_exps"));
        let shape = ExpertShape {
            n_embd: gate.dims.get(0) as u32,
            n_ff: gate.dims.get(1) as u32,
            n_experts,
            top_k,
            gate_ty: gate.ty,
            down_ty: down.ty,
            form: ExpertForm::PLAIN,
        };
        if shape.check().is_err() {
            eprintln!("blk.{index}: no many-row kernel for {} / {}", gate.ty, down.ty);
            continue;
        }
        let (gate_bytes, down_bytes) =
            (shape.pair_bytes().unwrap() as usize, shape.down_bytes().unwrap() as usize);
        let gguf = &gguf;
        let layer = Layer {
            name: format!("blk.{index} ({} / {})", gate.ty, down.ty),
            shape,
            expert: Box::new(move |e| {
                let e = e as usize;
                [
                    gguf.data(gate)[e * gate_bytes..(e + 1) * gate_bytes].to_vec(),
                    gguf.data(up)[e * gate_bytes..(e + 1) * gate_bytes].to_vec(),
                    gguf.data(down)[e * down_bytes..(e + 1) * down_bytes].to_vec(),
                ]
            }),
        };
        for (n_rows, tile) in [(1u32, 8u32), (5, 16), (12, 8)] {
            let x = activations(&mut rng, n_rows, shape.n_embd);
            let picks = picks(&Pattern::Random, &shape, n_rows, &mut rng);
            // Only the experts the rows pick are put on the device.
            let present = |e: u32| picks.ids.contains(&e);
            for gpu in gpus {
                let dev = check_layer(gpu, &layer, &x, &picks, n_rows, tile, &present);
                assert!(dev.hidden <= 2e-3, "hidden values off by {}", dev.hidden);
                assert!(dev.out <= 2e-3, "output off by {}", dev.out);
            }
        }
    }
}
