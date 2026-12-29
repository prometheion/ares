//! Tests of the kernels of the mixture of experts (`ExpertKernels`), the twins of
//! `crates/cuda/tests/experts.rs`: the same layers, references and bounds, so that both backends
//! are held to one standard. The weight blocks of every type come from the CUDA tests' helper
//! (`ares_testing::blocks`).
//!
//! They open the GPUs, so they run only with `ARES_TEST_VULKAN=1`:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 cargo test -p ares-vulkan --test experts -- --test-threads=1 --nocapture
//! ```
//!
//! `ARES_TEST_GGUF=<model.gguf>` adds the blocks of the file's tensors as experts.
//!
//! What is checked, against `ares_quant` as the exact arithmetic:
//!
//! - *The router*: each row's picks and weights equal the reference's softmax and top K, with
//!   equal values in the order of the index; the pruned router computes what its rule says; the
//!   prediction names what later routers pick.
//! - *The experts compute what they say* (tight): the device's quantized hidden values equal
//!   `silu(gate x^) * (up x^)` of the exact weights and the dequantized activations to within
//!   their rounding step, and the output equals the exact weighted sum of `down h^` over the
//!   device's own hidden values, to f32 rounding.
//! - *Quantizing costs little* (loose): the output is close to the exact layer.
//! - A row gets the same bits alone and in a step of several rows.
//! - An expert that the router found missing and that is in its slot (or claimed by the host,
//!   with the host's sums delivered) before the launch is computed (or taken from the host); one
//!   that never comes leaves NaN in the rows that wanted it after a bounded wait.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use ares_core::GgmlType;
use ares_quant::act;
use ares_vulkan::{
    Activation, BiasOn, Device, DeviceBuffer, EXPERT_DEFAULT_POLLS, ExpertChoice, ExpertForm,
    ExpertKernels, ExpertShape, HostShare, Kernels, NearEntry, PredictedList, Prune, PruneLayer,
    PruneRule, PruneWeights, RouteRecord, RouterForm, Score, Stream, test_devices,
};

use ares_testing::Rng;
use ares_testing::blocks;

use blocks::{blocks_of, random_blocks_of_one_size, real_blocks};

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

struct Gpu {
    device: Device,
    kernels: Kernels,
    experts: ExpertKernels,
}

/// The devices every test shares, opened once and never closed. With `ARES_TEST_VULKAN` set, a
/// device that refuses the kernels is named ("skipped on ...": nothing ran there), and a run in
/// which every device refuses them fails, so that it cannot pass without a launch.
fn gpus() -> Option<&'static [Gpu]> {
    static GPUS: OnceLock<Result<Option<&'static [Gpu]>, String>> = OnceLock::new();
    let opened = GPUS.get_or_init(|| {
        if std::env::var_os("ARES_TEST_VULKAN").is_none() {
            eprintln!("skipped: set ARES_TEST_VULKAN=1 to run the tests that open GPUs");
            return Ok(None);
        }
        let ordinals = test_devices().expect("the Vulkan loader");
        let mut refused = Vec::new();
        let opened: Vec<Gpu> = ordinals
            .into_iter()
            .filter_map(|i| {
                let device = Device::open(i).expect("open device");
                let kernels = Kernels::load(&device).expect("load kernels");
                match ExpertKernels::load(&device) {
                    Ok(experts) => Some(Gpu { device, kernels, experts }),
                    Err(e) => {
                        eprintln!("skipped on {}: {e}", device.info().name);
                        refused.push(format!("{}: {e}", device.info().name));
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
        if opened.is_empty() {
            return Err(format!(
                "ARES_TEST_VULKAN is set and no device runs the expert kernels, so nothing \
                 would be tested: {}",
                if refused.is_empty() { "no device".to_owned() } else { refused.join("; ") }
            ));
        }
        Ok(Some(Box::leak(opened.into_boxed_slice()) as &'static [Gpu]))
    });
    match opened {
        Ok(gpus) => *gpus,
        Err(why) => panic!("{why}"),
    }
}

/// A layer to test on: its router and a way to get an expert's matrices.
struct Layer<'a> {
    name: String,
    shape: ExpertShape,
    /// `n_experts` rows of `n_embd`.
    router: Vec<f32>,
    /// What the router adds for the choice, a value an expert.
    bias: Option<Vec<f32>>,
    /// Expert -> (gate, up, down) in the file's bytes.
    expert: Box<dyn Fn(u32) -> [Vec<u8>; 3] + 'a>,
}

fn synthetic_layer(gate_ty: GgmlType, seed: u64) -> Layer<'static> {
    synthetic_layer_of(gate_ty, GgmlType::Q2_0, seed)
}

/// A layer with gate and up of `gate_ty` and down of `down_ty`: rows of 512 values for gate and
/// up, and for down of 128 or of the type's block if that is larger.
fn synthetic_layer_of(gate_ty: GgmlType, down_ty: GgmlType, seed: u64) -> Layer<'static> {
    synthetic_layer_in(gate_ty, down_ty, Activation::PLAIN, seed)
}

/// [`synthetic_layer_of`] with experts of `activation`: of two matrices for one without a gate.
fn synthetic_layer_in(
    gate_ty: GgmlType,
    down_ty: GgmlType,
    activation: Activation,
    seed: u64,
) -> Layer<'static> {
    let shape = ExpertShape {
        n_embd: 512,
        n_ff: down_ty.block_values().max(128),
        n_experts: 96,
        top_k: 4,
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

/// A layer of `shape` with a random router and experts whose matrices are the blocks that
/// `blocks(rng, type, number of blocks)` gives.
fn layer_of(
    name: String,
    shape: ExpertShape,
    seed: u64,
    blocks: &mut dyn FnMut(&mut Rng, GgmlType, usize) -> Vec<u8>,
) -> Layer<'static> {
    let (gate_ty, down_ty) = (shape.gate_ty, shape.down_ty);
    let mut rng = Rng(seed);
    let router = (0..shape.n_experts * shape.router_width()).map(|_| rng.unit() * 0.1).collect();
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
    Layer {
        name,
        shape,
        router,
        bias: None,
        expert: Box::new(move |e| experts[e as usize].clone()),
    }
}

/// Mistral 5 Nano's widths: 768 values in, 4096 inside, MXFP4 without a gate behind a squared
/// ReLU, and a router that reads 3072 values.
fn mistral_layer(seed: u64) -> Layer<'static> {
    let shape = ExpertShape {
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
    };
    layer_of("Mistral's widths".into(), shape, seed, &mut random_blocks_of_one_size)
}

/// One row by the exact rule: every expert's score and what it ranks by, and the picks as
/// (expert, weight), the first choice first.
type Routed = (Vec<f32>, Vec<f32>, Vec<(u32, f32)>);

fn reference_route(layer: &Layer<'_>, x: &[f32]) -> Routed {
    let (n, e) = (layer.shape.router_width() as usize, layer.shape.n_experts as usize);
    let logits: Vec<f32> = (0..e)
        .map(|i| {
            layer.router[i * n..(i + 1) * n]
                .iter()
                .zip(x)
                .map(|(w, v)| f64::from(*w) * f64::from(*v))
                .sum::<f64>() as f32
        })
        .collect();
    reference_picks(&layer.shape, &logits, layer.bias.as_deref())
}

fn reference_picks(shape: &ExpertShape, logits: &[f32], bias: Option<&[f32]>) -> Routed {
    let router = &shape.form.router;
    let score = router.scores(logits);
    let choice = router.choices(logits, &score, bias);
    let picks = router.picks(&score, &choice, shape.top_k as usize);
    (score, choice, picks)
}

/// The forms of a router, each with a bias but the plain one.
fn router_forms() -> [RouterForm; 5] {
    let form = |score, bias_on, scale, floor| RouterForm { score, bias_on, scale, floor };
    [
        RouterForm::PLAIN,
        form(Score::Sigmoid, BiasOn::Score, 3.16, 1e-20),
        form(Score::SqrtSoftplus, BiasOn::Score, 1.5, 1e-20),
        form(Score::Sigmoid, BiasOn::Logit, 1.0, 1.0 / 16384.0),
        form(Score::Softmax, BiasOn::Logit, 0.5, 1.0 / 16384.0),
    ]
}

/// `layer` with a router of `form` and, unless it is the plain one, a bias that changes picks,
/// drawn from `seed` so that two routers of a test have biases of their own.
fn with_router(mut layer: Layer<'static>, form: RouterForm, seed: u64) -> Layer<'static> {
    layer.shape.form.router = form;
    if form != RouterForm::PLAIN {
        let mut rng = Rng(0xB1A5 + seed);
        layer.bias = Some((0..layer.shape.n_experts).map(|_| rng.unit() * 0.3).collect());
        layer.name = format!("{}, {form:?}", layer.name);
    }
    layer
}

/// The activations beside SwiGLU: its clamps and the squared ReLU of experts without a gate,
/// with the bounds of the models that have them and with bounds that nearly every value meets.
fn activations_of_models() -> [Activation; 4] {
    [
        Activation::SwiGlu { clamp: Some(10.0) },
        Activation::SwiGlu { clamp: Some(0.5) },
        Activation::SquaredRelu { bound: 16.0 },
        Activation::SquaredRelu { bound: 1.0 },
    ]
}

/// `w` (rows of `n_in` values of `ty`) times `x`, exactly.
fn product(ty: GgmlType, w: &[u8], n_in: usize, x: &[f32]) -> Vec<f64> {
    let row_bytes = ty.bytes_for(n_in as u64).unwrap() as usize;
    let mut row = vec![0.0f32; n_in];
    w.chunks_exact(row_bytes)
        .map(|bytes| {
            ares_quant::dequantize(ty, bytes, &mut row).unwrap();
            row.iter().zip(x).map(|(w, v)| f64::from(*w) * f64::from(*v)).sum()
        })
        .collect()
}

/// What a run of a layer left on the device.
struct Run {
    record: Vec<u8>,
    hidden: Vec<u8>,
    out: Vec<f32>,
    /// Expert -> slot, as the table had it.
    slots: BTreeMap<u32, u32>,
}

/// Device memory of one layer step.
struct Rig<'a> {
    gpu: &'a Gpu,
    experts: ExpertKernels,
    stream: Stream,
    router: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    x: DeviceBuffer,
    act: DeviceBuffer,
    logits: DeviceBuffer,
    table: DeviceBuffer,
    record: DeviceBuffer,
    hidden: DeviceBuffer,
    out: DeviceBuffer,
    pool: DeviceBuffer,
    host: Option<DeviceBuffer>,
}

impl<'a> Rig<'a> {
    fn new(gpu: &'a Gpu, layer: &Layer<'_>, n_rows: u32, n_slots: u64) -> Self {
        let device = &gpu.device;
        let shape = &layer.shape;
        let router = DeviceBuffer::new(device, shape.router_bytes()).unwrap();
        router.write(0, &f32_bytes(&layer.router)).unwrap();
        let bias = layer.bias.as_ref().map(|bias| {
            let buffer = DeviceBuffer::new(device, 4 * bias.len() as u64).unwrap();
            buffer.write(0, &f32_bytes(bias)).unwrap();
            buffer
        });
        let values = u64::from(n_rows) * u64::from(shape.n_embd);
        let read = shape.router_width().max(shape.n_embd);
        let table = DeviceBuffer::new(device, 4 * u64::from(shape.n_experts)).unwrap();
        table.write(0, &vec![0xFF; 4 * shape.n_experts as usize]).unwrap();
        Self {
            gpu,
            experts: gpu.experts.clone(),
            stream: Stream::new(device).unwrap(),
            router,
            bias,
            x: DeviceBuffer::new(device, 4 * u64::from(n_rows) * u64::from(read)).unwrap(),
            act: DeviceBuffer::new(device, Kernels::quantized_activation_bytes(read, n_rows))
                .unwrap(),
            logits: DeviceBuffer::new(device, shape.logits_bytes(n_rows)).unwrap(),
            table,
            record: DeviceBuffer::new(device, shape.record_bytes(n_rows)).unwrap(),
            hidden: DeviceBuffer::new(device, shape.hidden_bytes(n_rows)).unwrap(),
            out: DeviceBuffer::new(device, values * 4).unwrap(),
            pool: DeviceBuffer::new(device, n_slots.max(1) * shape.slot_bytes().unwrap()).unwrap(),
            host: None,
        }
    }

    /// A rig whose experts may be claimed by the host: its share, zeroed.
    fn with_host(gpu: &'a Gpu, layer: &Layer<'_>, n_rows: u32, n_slots: u64) -> Self {
        let mut rig = Self::new(gpu, layer, n_rows, n_slots);
        let bytes = layer.shape.host_share_bytes(n_rows);
        let host = DeviceBuffer::new(&gpu.device, bytes).unwrap();
        host.write(0, &vec![0u8; bytes as usize]).unwrap();
        rig.host = Some(host);
        rig
    }

    /// Where the router's bias is, if it has one.
    fn bias_at(&self) -> Option<ares_vulkan::DevicePtr> {
        self.bias.as_ref().map(DeviceBuffer::ptr)
    }

    /// Quantizes the rows and routes them; returns the record.
    fn route(&self, shape: &ExpertShape, x: &[f32], n_rows: u32, token: u32) -> Vec<u8> {
        self.x.write(0, &f32_bytes(x)).unwrap();
        // SAFETY: the buffers were sized for this shape and number of rows.
        unsafe {
            self.gpu
                .kernels
                .quantize_activations(
                    &self.stream,
                    self.x.ptr(),
                    self.act.ptr(),
                    shape.router_width(),
                    n_rows,
                )
                .unwrap();
            self.experts
                .route(
                    &self.stream,
                    shape,
                    self.router.ptr(),
                    self.bias_at(),
                    self.act.ptr(),
                    self.logits.ptr(),
                    self.table.ptr(),
                    self.record.ptr(),
                    n_rows,
                    token,
                )
                .unwrap();
        }
        self.stream.synchronize().unwrap();
        let mut record = vec![0u8; shape.record_bytes(n_rows) as usize];
        self.record.read(0, &mut record).unwrap();
        record
    }

    fn put_expert(&self, shape: &ExpertShape, slot: u32, matrices: &[Vec<u8>; 3]) {
        let base = u64::from(slot) * shape.slot_bytes().unwrap();
        self.pool.write(base, &matrices[0]).unwrap();
        self.pool.write(base + shape.up_offset().unwrap(), &matrices[1]).unwrap();
        self.pool.write(base + shape.down_offset().unwrap(), &matrices[2]).unwrap();
    }

    fn set_entry(&self, expert: u32, slot: i32) {
        self.table.write(4 * u64::from(expert), &slot.to_le_bytes()).unwrap();
    }

    fn enqueue_experts(&self, shape: &ExpertShape, n_rows: u32, groups: Option<u32>) {
        let zeros = vec![0u8; (n_rows * shape.n_embd * 4) as usize];
        self.out.write(0, &zeros).unwrap();
        // SAFETY: the buffers were sized for this shape and number of rows, and the table
        // names slots of the pool that hold the experts.
        unsafe {
            self.experts
                .experts(
                    &self.stream,
                    shape,
                    self.pool.ptr(),
                    self.table.ptr(),
                    None,
                    self.record.ptr(),
                    self.act.ptr(),
                    self.hidden.ptr(),
                    self.out.ptr(),
                    self.host.as_ref().map(DeviceBuffer::ptr),
                    n_rows,
                    groups,
                )
                .unwrap();
        }
    }

    fn read_out(&self, shape: &ExpertShape, n_rows: u32) -> (Vec<u8>, Vec<f32>) {
        let mut hidden = vec![0u8; shape.hidden_bytes(n_rows) as usize];
        self.hidden.read(0, &mut hidden).unwrap();
        let mut out = vec![0u8; (n_rows * shape.n_embd * 4) as usize];
        self.out.read(0, &mut out).unwrap();
        (hidden, bytes_f32(&out))
    }
}

/// Routes `x` with an empty table (every pick missing, as a step finds experts that are not on
/// the device), puts every picked expert into a slot (slots in a scrambled order, so that a slot
/// is never the expert's number), then computes the experts.
fn run_layer(gpu: &Gpu, layer: &Layer<'_>, x: &[f32], n_rows: u32, groups: bool) -> Run {
    let shape = &layer.shape;
    let rig = Rig::new(gpu, layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
    let record = rig.route(shape, x, n_rows, 77);
    let slots = load_experts(&rig, layer, &record, n_rows);
    rig.enqueue_experts(shape, n_rows, groups.then_some(slots.len() as u32));
    rig.stream.synchronize().unwrap();
    let (hidden, out) = rig.read_out(shape, n_rows);
    assert_eq!(rig.experts.hidden_order(shape), 0, "the hidden values are in their order");
    Run { record, hidden, out, slots }
}

/// Loads the experts `record` picks into slots of `rig`, in a scrambled order so that a slot is
/// never the expert's number, and returns the slot of each.
fn load_experts(
    rig: &Rig<'_>,
    layer: &Layer<'_>,
    record: &[u8],
    n_rows: u32,
) -> BTreeMap<u32, u32> {
    let shape = &layer.shape;
    let parsed = RouteRecord::parse(record, shape.top_k, n_rows).expect("a record");
    assert_eq!(parsed.token(), 77);
    let picked: Vec<u32> = parsed.groups().map(|g| g.expert).collect();
    assert_eq!(parsed.n_missing(), picked.len(), "the table was empty");
    let n_slots = picked.len() as u32 + 2;
    let mut slots = BTreeMap::new();
    for (i, expert) in picked.iter().enumerate() {
        let slot = (i as u32 * 7 + 3) % n_slots;
        let slot =
            (slot..n_slots).chain(0..slot).find(|s| !slots.values().any(|u| u == s)).unwrap();
        rig.put_expert(shape, slot, &(layer.expert)(*expert));
        rig.set_entry(*expert, slot as i32);
        slots.insert(*expert, slot);
    }
    slots
}

/// The deviations of a run from the references.
struct Deviation {
    hidden_steps: f64,
    tight: f64,
    loose: f64,
}

fn check_run(layer: &Layer<'_>, x: &[f32], n_rows: u32, run: &Run) -> Deviation {
    check_route(layer, x, n_rows, &run.record);
    check_experts(layer, x, n_rows, run)
}

/// The router of `run`: the picks and weights of every row for `x`, whose rows are the router's
/// width.
fn check_route(layer: &Layer<'_>, x: &[f32], n_rows: u32, run_record: &[u8]) {
    let shape = &layer.shape;
    let (n, k) = (shape.router_width() as usize, shape.top_k as usize);
    let record = RouteRecord::parse(run_record, shape.top_k, n_rows).expect("a record");

    // The router: picks and weights of every row.
    for row in 0..n_rows as usize {
        let (_, choice, reference) = reference_route(layer, &x[row * n..(row + 1) * n]);
        let ids: Vec<u32> = record.ids(row).collect();
        let weights: Vec<f32> = record.weights(row).collect();
        let last = choice[reference[k - 1].0 as usize];
        let mut seen = Vec::new();
        for (j, (id, weight)) in ids.iter().zip(&weights).enumerate() {
            assert!(!seen.contains(id), "{}: row {row} picked {id} twice", layer.name);
            seen.push(*id);
            let c = choice[*id as usize];
            assert!(
                c >= last - 1e-4 * last.abs(),
                "{}: row {row} picked {id} (choice {c}) below the reference's last ({last})",
                layer.name
            );
            if j > 0 {
                let before = choice[ids[j - 1] as usize];
                assert!(
                    c <= before + 1e-4 * before.abs(),
                    "{}: row {row} picks out of order",
                    layer.name
                );
            }
            if let Some((_, w)) = reference.iter().find(|(e, _)| e == id) {
                assert!(
                    (weight - w).abs() <= 1e-4 * w.abs(),
                    "{}: row {row} expert {id}: weight {weight}, reference {w}",
                    layer.name
                );
            }
        }
        let scale = shape.form.router.scale;
        assert!((weights.iter().sum::<f32>() - scale).abs() < 1e-5 * scale);
    }
}

/// The experts of `run`: the hidden values and the output for `x`, whose rows are the experts'
/// width.
fn check_experts(layer: &Layer<'_>, x: &[f32], n_rows: u32, run: &Run) -> Deviation {
    let shape = &layer.shape;
    let (n, ff, k) = (shape.n_embd as usize, shape.n_ff as usize, shape.top_k as usize);
    let record = RouteRecord::parse(&run.record, shape.top_k, n_rows).expect("a record");

    // The groups: every picked expert once, ascending, with its rows.
    let groups: Vec<_> = record.groups().collect();
    assert!(groups.windows(2).all(|w| w[0].expert < w[1].expert));
    for row in 0..n_rows as usize {
        for (id, weight) in record.ids(row).zip(record.weights(row)) {
            let group = groups.iter().find(|g| g.expert == id).expect("a group per pick");
            assert!(group.rows >> row & 1 == 1);
            assert_eq!(group.weight[row], weight);
        }
    }
    assert_eq!(groups.iter().map(|g| g.rows.count_ones()).sum::<u32>(), n_rows * shape.top_k);

    // The experts.
    let pairs = k * n_rows as usize;
    let scales_at = (pairs * ff).next_multiple_of(16);
    let mut exact = vec![0.0f64; n_rows as usize * n];
    let mut from_device_hidden = vec![0.0f64; n_rows as usize * n];
    let mut hidden_steps = 0.0f64;
    let mut pair = 0;
    for group in &groups {
        let [gate, up, down] = (layer.expert)(group.expert);
        assert!(run.slots.contains_key(&group.expert));
        for row in (0..n_rows as usize).filter(|b| group.rows >> b & 1 == 1) {
            let xr = &x[row * n..(row + 1) * n];
            let weight = f64::from(group.weight[row]);

            // Exact: unquantized activations, unquantized hidden values.
            let g = product(shape.gate_ty, &gate, n, xr);
            let u = product(shape.gate_ty, &up, n, xr);
            let h = shape.form.activation.hidden(&g, &u);
            let h: Vec<f32> = h.iter().map(|h| *h as f32).collect();
            for (o, d) in
                exact[row * n..(row + 1) * n].iter_mut().zip(product(shape.down_ty, &down, ff, &h))
            {
                *o += weight * d;
            }

            // Tight, stage 1: the device's hidden values against the same formula on the
            // dequantized activations.
            let xq = act::dequantized(xr);
            let g = product(shape.gate_ty, &gate, n, &xq);
            let u = product(shape.gate_ty, &up, n, &xq);
            let wanted = shape.form.activation.hidden(&g, &u);
            let q = &run.hidden[pair * ff..(pair + 1) * ff];
            let scales =
                bytes_f32(&run.hidden[scales_at + pair * (ff / 32) * 8..][..(ff / 32) * 8]);
            let mut device_h = vec![0.0f32; ff];
            for (j, h) in device_h.iter_mut().enumerate() {
                let d = scales[2 * (j / 32)];
                *h = d * f32::from(q[j] as i8);
                let want = wanted[j];
                let step = f64::from(d).max(1e-12);
                let steps = ((f64::from(*h) - want).abs() - 1e-4 * want.abs()) / step;
                assert!(steps.is_finite(), "{}: hidden value {j} is {h}, not {want}", layer.name);
                hidden_steps = hidden_steps.max(steps);
            }
            for (group_of_32, s) in q.chunks(32).zip(scales.chunks(2)) {
                let codes: i32 = group_of_32.iter().map(|c| i32::from(*c as i8)).sum();
                assert!((s[1] - s[0] * codes as f32).abs() <= 1e-5 * s[1].abs().max(1e-20));
            }

            // Tight, stage 2: down times the device's own hidden values.
            for (o, d) in from_device_hidden[row * n..(row + 1) * n].iter_mut().zip(product(
                shape.down_ty,
                &down,
                ff,
                &device_h,
            )) {
                *o += weight * d;
            }
            pair += 1;
        }
    }
    let rel = |reference: &[f64]| {
        let err: f64 =
            run.out.iter().zip(reference).map(|(o, r)| (f64::from(*o) - r).powi(2)).sum();
        let norm: f64 = reference.iter().map(|r| r * r).sum();
        (err / norm).sqrt()
    };
    Deviation { hidden_steps, tight: rel(&from_device_hidden), loose: rel(&exact) }
}

fn assert_close(layer: &Layer<'_>, device: &Device, n_rows: u32, dev: &Deviation) {
    eprintln!(
        "{} rows {n_rows} on {}: hidden within {:.3} steps, down tight {:.2e}, layer vs exact {:.3} % rms",
        layer.name,
        device.info().name,
        dev.hidden_steps,
        dev.tight,
        dev.loose * 100.0
    );
    assert!(
        dev.hidden_steps.is_finite() && dev.tight.is_finite() && dev.loose.is_finite(),
        "{}: a distance is not a number",
        layer.name
    );
    assert!(dev.hidden_steps <= 0.51, "hidden values off by {} steps", dev.hidden_steps);
    assert!(dev.tight <= 2e-5, "down product off by {}", dev.tight);
    // What int8 activations cost, and not a mistake: more where a tight clamp leaves little of
    // the values, or the hidden values are squares.
    let bound = if layer.shape.form.activation == Activation::PLAIN { 0.05 } else { 0.25 };
    assert!(dev.loose <= bound, "layer off by {} from the exact arithmetic", dev.loose);
}

/// The choice of kernels per shape (`ares_cuda::ExpertKernels::choice`, `keep_choice`,
/// `measure`): one form here, so measuring chooses the default and marks it as measured, and a
/// kept choice is returned as it was kept.
#[test]
fn the_choice_of_kernels_is_kept_per_shape() {
    let Some(gpus) = gpus() else { return };
    let shape = |gate_ty| ExpertShape {
        n_embd: 512,
        n_ff: 128,
        n_experts: 96,
        top_k: 4,
        gate_ty,
        down_ty: GgmlType::Q2_0,
        form: ExpertForm::PLAIN,
    };
    for gpu in gpus {
        let experts = &gpu.experts;
        let (a, b) = (shape(GgmlType::IQ2_S), shape(GgmlType::Q4_K));
        assert_eq!(experts.choice(&a), ExpertChoice::DEFAULT);
        let measured = experts.measure(&a, &[]).unwrap();
        assert_eq!(measured, ExpertChoice { measured: true, ..ExpertChoice::DEFAULT });
        assert_eq!(experts.choice(&a), measured);
        let kept = ExpertChoice { gate_up_w4: [true; 4], ..ExpertChoice::DEFAULT };
        experts.keep_choice(&b, kept);
        assert_eq!(experts.choice(&b), kept);
        assert_eq!(experts.choice(&a), measured, "another shape keeps its choice");
        let bad = ExpertShape { n_embd: 100, ..a };
        assert!(experts.measure(&bad, &[]).is_err(), "a shape the kernels cannot run");
    }
}

#[test]
fn router_orders_equal_values_by_index() {
    let Some(gpus) = gpus() else { return };
    // Experts 2 i and 2 i + 1 have the same router row, so the same logit.
    let mut layer = synthetic_layer(GgmlType::IQ2_S, 11);
    let n = layer.shape.n_embd as usize;
    for pair in 0..layer.shape.n_experts as usize / 2 {
        let (a, b) = layer.router.split_at_mut((2 * pair + 1) * n);
        b[..n].copy_from_slice(&a[2 * pair * n..]);
    }
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..3 * n).map(|_| rng.activation()).collect();
    for gpu in gpus {
        let rig = Rig::new(gpu, &layer, 3, 1);
        let record = rig.route(&layer.shape, &x, 3, 1);
        let record = RouteRecord::parse(&record, layer.shape.top_k, 3).unwrap();
        for row in 0..3 {
            let ids: Vec<u32> = record.ids(row).collect();
            assert_eq!(ids.len(), 4);
            assert!(ids[0].is_multiple_of(2) && ids[1] == ids[0] + 1, "row {row}: {ids:?}");
            assert!(ids[2].is_multiple_of(2) && ids[3] == ids[2] + 1, "row {row}: {ids:?}");
            let weights: Vec<f32> = record.weights(row).collect();
            assert_eq!(weights[0], weights[1]);
            assert_eq!(weights[2], weights[3]);
        }
    }
}

/// The router of a layer of many experts, as Flash-Next's 512 with ten picks: experts i,
/// i + 160 and i + 320 have the same router row, so the picks end inside runs of equal
/// probabilities; with a router of zeros every expert has the same probability.
#[test]
fn the_router_picks_among_many_experts_by_the_rule() {
    let Some(gpus) = gpus() else { return };
    let shape = ExpertShape {
        n_embd: 512,
        n_ff: 128,
        n_experts: 512,
        top_k: 10,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
        form: ExpertForm::PLAIN,
    };
    let mut layer = layer_of("many experts".into(), shape, 41, &mut random_blocks_of_one_size);
    let n = shape.n_embd as usize;
    for expert in 0..160 {
        let row = layer.router[expert * n..(expert + 1) * n].to_vec();
        for copy in [expert + 160, expert + 320] {
            layer.router[copy * n..(copy + 1) * n].copy_from_slice(&row);
        }
    }
    let zeros = Layer {
        name: "a router of zeros".into(),
        shape,
        router: vec![0.0; layer.router.len()],
        bias: None,
        expert: Box::new(|_| unreachable!("no expert is computed")),
    };
    let mut rng = Rng(43);
    for layer in [&layer, &zeros] {
        for n_rows in [1u32, 3, 8] {
            let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
            for gpu in gpus {
                let rig = Rig::new(gpu, layer, n_rows, 1);
                let record = rig.route(&shape, &x, n_rows, 1);
                let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
                for row in 0..n_rows as usize {
                    let (_, _, expected) = reference_route(layer, &x[row * n..(row + 1) * n]);
                    let ids: Vec<u32> = record.ids(row).collect();
                    let weights: Vec<f32> = record.weights(row).collect();
                    let want: Vec<u32> = expected.iter().map(|(e, _)| *e).collect();
                    assert_eq!(ids, want, "{}, row {row} of {n_rows}", layer.name);
                    for (j, (_, weight)) in expected.iter().enumerate() {
                        assert!(
                            (weights[j] - weight).abs() <= 1e-4 * weight.max(1e-3),
                            "{}, row {row} of {n_rows}, pick {j}: weight {} against {weight}",
                            layer.name,
                            weights[j]
                        );
                    }
                }
            }
        }
    }
}

/// The selection alone, on logits a real router may give: from far below zero, where a score
/// is a small number, to above it. Every form, few rows and many, 16 to 1024 experts, and with
/// one expert that the bias lifts into every row's picks while its weight stays its score's.
#[test]
fn a_router_ranks_and_weighs_as_its_form_says() {
    let Some(gpus) = gpus() else { return };
    let mut rng = Rng(0x0F0A);
    for form in router_forms() {
        for (n_experts, top_k) in [(16u32, 16u32), (96, 4), (384, 6), (512, 10), (1024, 16)] {
            let shape = ExpertShape {
                n_embd: 512,
                n_ff: 128,
                n_experts,
                top_k,
                gate_ty: GgmlType::Q8_0,
                down_ty: GgmlType::Q8_0,
                form: ExpertForm { router: form, ..ExpertForm::PLAIN },
            };
            let e = n_experts as usize;
            let mut bias: Vec<f32> = (0..e).map(|_| rng.unit() * 0.2).collect();
            let lifted = e / 3;
            bias[lifted] = 100.0;
            let bias = (form != RouterForm::PLAIN).then_some(bias);
            let layer = Layer {
                name: format!("{n_experts} experts, {form:?}"),
                shape,
                router: vec![0.0; shape.router_bytes() as usize / 4],
                bias,
                expert: Box::new(|_| unreachable!("no expert is computed")),
            };
            for n_rows in [1u32, 3, 8, 70] {
                // Rows from -60 to 10, and rows of small scores alone, under the floor of 2^-14
                // for a sigmoid.
                let logits: Vec<f32> = (0..n_rows as usize * e)
                    .map(|i| {
                        let row = i / e;
                        let v = rng.unit();
                        if row % 3 == 2 { v * 5.0 - 25.0 } else { v * 35.0 - 25.0 }
                    })
                    .collect();
                for gpu in gpus {
                    let rig = Rig::new(gpu, &layer, n_rows, 1);
                    rig.logits.write(0, &f32_bytes(&logits)).unwrap();
                    // SAFETY: the buffers were sized for this shape and number of rows.
                    unsafe {
                        if n_rows <= 8 {
                            rig.experts
                                .select(
                                    &rig.stream,
                                    &shape,
                                    rig.logits.ptr(),
                                    rig.bias_at(),
                                    rig.table.ptr(),
                                    rig.record.ptr(),
                                    n_rows,
                                    7,
                                )
                                .unwrap();
                        } else {
                            rig.experts
                                .pick_rows(
                                    &rig.stream,
                                    &shape,
                                    rig.logits.ptr(),
                                    rig.bias_at(),
                                    rig.record.ptr(),
                                    n_rows,
                                )
                                .unwrap();
                        }
                    }
                    rig.stream.synchronize().unwrap();
                    let cap = (n_rows * top_k) as usize;
                    let mut record = vec![0u8; 16 + 8 * cap];
                    rig.record.read(0, &mut record).unwrap();
                    let weights = bytes_f32(&record[16 + 4 * cap..]);
                    for row in 0..n_rows as usize {
                        let what = format!("{}, row {row} of {n_rows}", layer.name);
                        let (score, _, want) = reference_picks(
                            &shape,
                            &logits[row * e..(row + 1) * e],
                            layer.bias.as_deref(),
                        );
                        for (j, (expert, weight)) in want.iter().enumerate() {
                            let at = row * top_k as usize + j;
                            let id = u32::from_le_bytes(
                                record[16 + 4 * at..20 + 4 * at].try_into().unwrap(),
                            );
                            assert_eq!(id, *expert, "{what}, pick {j}");
                            assert!(
                                (weights[at] - weight).abs() <= 2e-5 * weight + 1e-30,
                                "{what}, pick {j}: weight {} against {weight}",
                                weights[at]
                            );
                        }
                        if layer.bias.is_some() {
                            assert_eq!(want[0].0 as usize, lifted, "{what}");
                            assert!(score[lifted] <= 4.0, "{what}: the bias is not in the score");
                        }
                    }
                }
            }
        }
    }
}

/// A router that reads wider rows than the experts do.
#[test]
fn a_router_reads_rows_of_its_own_width() {
    let Some(gpus) = gpus() else { return };
    let plain = synthetic_layer(GgmlType::IQ2_S, 51);
    let form = ExpertForm { router_width: Some(1536), ..plain.shape.form };
    let shape = ExpertShape { form, ..plain.shape };
    let layer = layer_of("a wide router".into(), shape, 52, &mut random_blocks_of_one_size);
    assert_eq!(layer.router.len(), 96 * 1536);
    route_many_rows(gpus, &layer);
    let mut rng = Rng(53);
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * 1536).map(|_| rng.activation()).collect();
        for gpu in gpus {
            let rig = Rig::new(gpu, &layer, n_rows, 1);
            let record = rig.route(&shape, &x, n_rows, 1);
            let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
            for row in 0..n_rows as usize {
                let (_, _, want) = reference_route(&layer, &x[row * 1536..(row + 1) * 1536]);
                let want: Vec<u32> = want.iter().map(|w| w.0).collect();
                assert_eq!(record.ids(row).collect::<Vec<_>>(), want, "row {row} of {n_rows}");
            }
        }
    }
}

/// Mistral 5 Nano's widths: experts of 768 values by 4096 in MXFP4 without a gate, behind a
/// squared ReLU, and a router that reads 3072 values. Decode steps route over the router's width
/// and compute the experts over their own width.
#[test]
fn experts_of_mistrals_widths_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let layer = mistral_layer(711);
    let shape = &layer.shape;
    let (router_n, n) = (shape.router_width() as usize, shape.n_embd as usize);
    let mut rng = Rng(713);
    for n_rows in [1u32, 2, 4, 8] {
        let x_router: Vec<f32> =
            (0..n_rows as usize * router_n).map(|_| rng.activation()).collect();
        let x_expert: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for gpu in gpus {
            let rig = Rig::new(gpu, &layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
            let record = rig.route(shape, &x_router, n_rows, 77);
            check_route(&layer, &x_router, n_rows, &record);
            let slots = load_experts(&rig, &layer, &record, n_rows);
            // The router's activations were wider: quantize the experts' own width for them.
            rig.x.write(0, &f32_bytes(&x_expert)).unwrap();
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                rig.gpu
                    .kernels
                    .quantize_activations(
                        &rig.stream,
                        rig.x.ptr(),
                        rig.act.ptr(),
                        shape.n_embd,
                        n_rows,
                    )
                    .unwrap();
            }
            rig.enqueue_experts(shape, n_rows, None);
            rig.stream.synchronize().unwrap();
            let (hidden, out) = rig.read_out(shape, n_rows);
            assert_eq!(rig.experts.hidden_order(shape), 0, "the hidden values are in their order");
            let run = Run { record, hidden, out, slots };
            let dev = check_experts(&layer, &x_expert, n_rows, &run);
            assert_close(&layer, &gpu.device, n_rows, &dev);
        }
    }
}

#[test]
fn the_routers_of_later_layers_predict_what_they_would_pick() {
    let Some(gpus) = gpus() else { return };
    let next = synthetic_layer(GgmlType::IQ2_S, 31);
    let after = synthetic_layer(GgmlType::IQ2_S, 32);
    predict_on(gpus, &next, &after);
    let shape = ExpertShape { n_embd: 512, n_ff: 128, n_experts: 512, top_k: 10, ..next.shape };
    let next = layer_of("many experts".into(), shape, 33, &mut random_blocks_of_one_size);
    let after = layer_of("many experts".into(), shape, 34, &mut random_blocks_of_one_size);
    predict_on(gpus, &next, &after);
    for form in router_forms().into_iter().skip(1) {
        let layer = |seed| with_router(synthetic_layer(GgmlType::IQ2_S, seed), form, seed);
        predict_on(gpus, &layer(35), &layer(36));
    }
}

fn predict_on(gpus: &[Gpu], next: &Layer<'_>, after: &Layer<'_>) {
    let shape = next.shape;
    let n = shape.n_embd as usize;
    let mut rng = Rng(17);
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for gpu in gpus {
            let rig = Rig::new(gpu, next, n_rows, 1);
            let second = DeviceBuffer::new(&gpu.device, shape.router_bytes()).unwrap();
            second.write(0, &f32_bytes(&after.router)).unwrap();
            // The second router's bias is its layer's, not the next layer's.
            let second_bias = after.bias.as_ref().map(|bias| {
                let buffer = DeviceBuffer::new(&gpu.device, 4 * bias.len() as u64).unwrap();
                buffer.write(0, &f32_bytes(bias)).unwrap();
                buffer
            });
            let second_bias_at = second_bias.as_ref().map(DeviceBuffer::ptr);
            let list_bytes = shape.predict_list_bytes(n_rows);
            let lists = DeviceBuffer::new(&gpu.device, 2 * list_bytes).unwrap();
            let logits = DeviceBuffer::new(&gpu.device, 2 * shape.logits_bytes(n_rows)).unwrap();
            let record = rig.route(&shape, &x, n_rows, 5);
            let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
            let predict =
                |routers: &[(ares_vulkan::DevicePtr, Option<ares_vulkan::DevicePtr>)],
                 token: u32| {
                    // SAFETY: the buffers were sized for this shape and number of rows.
                    unsafe {
                        rig.experts
                            .predict(
                                &rig.stream,
                                &shape,
                                routers,
                                rig.act.ptr(),
                                logits.ptr(),
                                lists.ptr(),
                                list_bytes,
                                n_rows,
                                token,
                            )
                            .unwrap();
                    }
                    rig.stream.synchronize().unwrap();
                    let mut host = vec![0u8; 2 * list_bytes as usize];
                    lists.read(0, &mut host).unwrap();
                    host
                };
            let host =
                predict(&[(rig.router.ptr(), rig.bias_at()), (second.ptr(), second_bias_at)], 99);
            for (d, layer) in [next, after].into_iter().enumerate() {
                let bytes = &host[d * list_bytes as usize..(d + 1) * list_bytes as usize];
                assert!(PredictedList::parse(bytes, 98).is_none(), "a list of another step");
                let list = PredictedList::parse(bytes, 99).expect("a list of this step");
                let mut best = BTreeMap::new();
                for row in 0..n_rows as usize {
                    let (_, _, picks) = reference_route(layer, &x[row * n..(row + 1) * n]);
                    for (rank, (expert, _)) in picks.iter().enumerate() {
                        let at = best.entry(*expert).or_insert(rank);
                        *at = (*at).min(rank);
                    }
                }
                let mut want: Vec<(usize, u32)> = best.into_iter().map(|(e, r)| (r, e)).collect();
                want.sort_unstable();
                let want: Vec<u32> = want.into_iter().map(|(_, e)| e).collect();
                let got: Vec<u32> = list.experts().collect();
                assert_eq!(got, want, "router {d}, {n_rows} rows on {}", gpu.device.info().name);
                if d == 0 {
                    let mut picked: Vec<u32> =
                        (0..n_rows as usize).flat_map(|row| record.ids(row)).collect();
                    picked.sort_unstable();
                    picked.dedup();
                    let mut named = got.clone();
                    named.sort_unstable();
                    assert_eq!(named, picked, "what the router picks when its layer runs");
                }
            }
            // One router alone leaves the second list as it was.
            let host = predict(&[(second.ptr(), second_bias_at)], 100);
            let one = PredictedList::parse(&host[..list_bytes as usize], 100).unwrap();
            let two = PredictedList::parse(&host[list_bytes as usize..], 99).unwrap();
            assert!(one.experts().eq(two.experts()), "the second list of before is untouched");
        }
    }
}

#[test]
fn the_router_routes_more_rows_than_a_decode_step_takes() {
    let Some(gpus) = gpus() else { return };
    for form in router_forms() {
        route_many_rows(gpus, &with_router(synthetic_layer(GgmlType::IQ2_S, 21), form, 21));
    }
}

fn route_many_rows(gpus: &[Gpu], layer: &Layer<'_>) {
    let shape = &layer.shape;
    let (n, k) = (shape.router_width() as usize, shape.top_k as usize);
    let mut rng = Rng(9);
    for n_rows in [9u32, 17, 70] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for gpu in gpus {
            let rig = Rig::new(gpu, layer, n_rows, 1);
            rig.x.write(0, &f32_bytes(&x)).unwrap();
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                gpu.kernels
                    .quantize_activation_rows(
                        &rig.stream,
                        rig.x.ptr(),
                        rig.act.ptr(),
                        shape.router_width(),
                        n_rows,
                    )
                    .unwrap();
                rig.experts
                    .logits_rows(
                        &rig.stream,
                        shape,
                        rig.router.ptr(),
                        rig.act.ptr(),
                        rig.logits.ptr(),
                        n_rows,
                    )
                    .unwrap();
                rig.experts
                    .pick_rows(
                        &rig.stream,
                        shape,
                        rig.logits.ptr(),
                        rig.bias_at(),
                        rig.record.ptr(),
                        n_rows,
                    )
                    .unwrap();
            }
            rig.stream.synchronize().unwrap();
            let mut record = vec![0u8; shape.record_bytes(n_rows) as usize];
            rig.record.read(0, &mut record).unwrap();
            let cap = n_rows as usize * k;
            let ids = &record[16..16 + 4 * cap];
            let weights = bytes_f32(&record[16 + 4 * cap..16 + 8 * cap]);
            for row in 0..n_rows as usize {
                let (_, _, expected) = reference_route(layer, &x[row * n..(row + 1) * n]);
                for (j, (expert, weight)) in expected.iter().enumerate() {
                    let at = row * k + j;
                    let id = u32::from_le_bytes(ids[4 * at..4 * at + 4].try_into().unwrap());
                    assert_eq!(id, *expert, "row {row} of {n_rows}, pick {j}");
                    assert!(
                        (weights[at] - weight).abs() <= 1e-4 * weight.max(1e-3),
                        "row {row} of {n_rows}, pick {j}: weight {} against {weight}",
                        weights[at]
                    );
                }
            }
        }
    }
}

/// What a pruned row computes by the rules of `kernels/expert_router.cuh`: (expert, weight) in
/// rank order. The CUDA tests' reference.
#[allow(clippy::too_many_arguments)]
fn reference_prune(
    shape: &ExpertShape,
    prune: &Prune,
    ids: &[u32],
    weights: &[f32],
    score: &[f32],
    choice: &[f32],
    cached: &[bool],
    near: &[Vec<NearEntry>],
) -> Vec<(u32, f32)> {
    let k = ids.len();
    let router = &shape.form.router;
    let mut touched: Vec<bool> = (0..k)
        .map(|j| {
            !cached[ids[j] as usize]
                && j as u32 >= prune.from_rank
                && weights[j] / router.scale < prune.below_weight
        })
        .collect();
    let mut stand: Vec<Option<(u32, f32)>> = vec![None; k];
    match prune.rule {
        PruneRule::Skip => {}
        PruneRule::Router => {
            let mut candidates: Vec<u32> = (0..choice.len() as u32)
                .filter(|e| cached[*e as usize] && !ids.contains(e))
                .collect();
            candidates
                .sort_by(|a, b| choice[*b as usize].total_cmp(&choice[*a as usize]).then(a.cmp(b)));
            let mut next = candidates.into_iter();
            for j in 0..k {
                if touched[j] {
                    stand[j] = next.next().map(|e| (e, 1.0));
                }
            }
        }
        PruneRule::Similar => {
            for j in 0..k {
                if !touched[j] {
                    continue;
                }
                let found = near[ids[j] as usize]
                    .iter()
                    .take_while(|n| {
                        (n.closeness.clamp(0.0, 1.0) * 65535.0).round()
                            >= (prune.min_closeness.clamp(0.0, 1.0) * 65535.0).round()
                    })
                    .find(|n| {
                        let y = u32::from(n.expert);
                        cached[y as usize]
                            && !ids.contains(&y)
                            && !stand.iter().flatten().any(|(s, _)| *s == y)
                    });
                stand[j] = found.map(|n| (u32::from(n.expert), n.scale));
                touched[j] = found.is_some();
            }
        }
    }
    let mut computed: Vec<(u32, f32, f32)> = Vec::new();
    for j in 0..k {
        if !touched[j] {
            computed.push((ids[j], score[ids[j] as usize], weights[j]));
        } else if let Some((y, scale)) = stand[j] {
            let kept =
                if prune.weights == PruneWeights::Scaled { weights[j] * scale } else { weights[j] };
            computed.push((y, score[y as usize], kept));
        }
    }
    let sum: f32 = computed.iter().map(|c| c.1).sum();
    computed
        .into_iter()
        .map(|(e, p, kept)| {
            (
                e,
                if prune.weights == PruneWeights::Renormalise {
                    p / sum.max(router.floor) * router.scale
                } else {
                    kept
                },
            )
        })
        .collect()
}

#[test]
fn a_pruned_router_computes_what_its_rule_says() {
    let Some(gpus) = gpus() else { return };
    for form in router_forms() {
        prune_by_every_rule(gpus, &with_router(synthetic_layer(GgmlType::IQ2_S, 31), form, 31));
    }
}

fn prune_by_every_rule(gpus: &[Gpu], layer: &Layer<'_>) {
    let shape = &layer.shape;
    let (n, k, e) = (shape.n_embd as usize, shape.top_k as usize, shape.n_experts as usize);
    let mut rng = Rng(77);
    let cached: Vec<bool> = (0..e).map(|_| rng.next() % 5 < 2).collect();
    let near_count = 6usize;
    let near: Vec<Vec<NearEntry>> = (0..e)
        .map(|x| {
            let mut closeness = 0.95;
            (0..near_count)
                .map(|i| {
                    closeness -= 0.1 + 0.05 * (rng.unit() + 1.0);
                    let y = (x + 1 + (rng.next() as usize + i * 7) % (e - 1)) % e;
                    NearEntry { expert: y as u16, closeness, scale: 0.5 + (rng.unit() + 1.0) }
                })
                .collect()
        })
        .collect();
    let cached_bytes: Vec<u8> = cached.iter().map(|c| u8::from(*c)).collect();
    let near_bytes: Vec<u8> = near.iter().flatten().flat_map(|n| n.to_bytes()).collect();
    let mut dials = Vec::new();
    for rule in [PruneRule::Skip, PruneRule::Router, PruneRule::Similar] {
        for weights in [PruneWeights::Keep, PruneWeights::Renormalise, PruneWeights::Scaled] {
            dials.push(Prune { weights, ..Prune::new(rule, 1) });
        }
    }
    dials.push(Prune { below_weight: 0.3, ..Prune::new(PruneRule::Skip, 0) });
    dials.push(Prune { min_closeness: 0.6, ..Prune::new(PruneRule::Similar, 0) });
    let all = vec![1u8; e];
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for gpu in gpus {
            let rig = Rig::new(gpu, layer, n_rows, 1);
            let plain = rig.route(shape, &x, n_rows, 5);
            let tables = DeviceBuffer::new(&gpu.device, (2 * e + near_bytes.len()) as u64).unwrap();
            tables.write(0, &cached_bytes).unwrap();
            tables.write(e as u64, &all).unwrap();
            tables.write(2 * e as u64, &near_bytes).unwrap();
            let route = |prune: &Prune, cached_at: u64| {
                let layer = PruneLayer {
                    cached: tables.ptr().offset(cached_at),
                    near: tables.ptr().offset(2 * e as u64),
                    near_count: near_count as u32,
                };
                // SAFETY: the buffers were sized for this shape and number of rows.
                unsafe {
                    gpu.kernels
                        .quantize_activations(
                            &rig.stream,
                            rig.x.ptr(),
                            rig.act.ptr(),
                            shape.n_embd,
                            n_rows,
                        )
                        .unwrap();
                    rig.experts
                        .route_pruned(
                            &rig.stream,
                            shape,
                            rig.router.ptr(),
                            rig.bias_at(),
                            rig.act.ptr(),
                            rig.logits.ptr(),
                            rig.table.ptr(),
                            rig.record.ptr(),
                            n_rows,
                            5,
                            prune,
                            &layer,
                        )
                        .unwrap();
                }
                rig.stream.synchronize().unwrap();
                let mut record = vec![0u8; shape.record_bytes(n_rows) as usize];
                rig.record.read(0, &mut record).unwrap();
                record
            };
            // Nothing in the file only: the record of the plain router, bit for bit.
            for prune in &dials {
                assert_eq!(route(prune, e as u64), plain, "{prune:?}, {n_rows} rows, all cached");
            }
            let mut touched_rows = 0;
            for prune in &dials {
                let record = route(prune, 0);
                let parsed = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
                let plain = RouteRecord::parse(&plain, shape.top_k, n_rows).unwrap();
                let groups: Vec<_> = parsed.groups().collect();
                assert!(groups.windows(2).all(|w| w[0].expert < w[1].expert));
                for row in 0..n_rows as usize {
                    let ids: Vec<u32> = parsed.ids(row).collect();
                    let weights: Vec<f32> = parsed.weights(row).collect();
                    assert_eq!(ids, plain.ids(row).collect::<Vec<_>>());
                    assert_eq!(weights, plain.weights(row).collect::<Vec<_>>());
                    let (score, choice, _) = reference_route(layer, &x[row * n..(row + 1) * n]);
                    let mut want = reference_prune(
                        shape, prune, &ids, &weights, &score, &choice, &cached, &near,
                    );
                    want.sort_by_key(|w| w.0);
                    let got: Vec<(u32, f32)> = groups
                        .iter()
                        .filter(|g| g.rows >> row & 1 == 1)
                        .map(|g| (g.expert, g.weight[row]))
                        .collect();
                    if want.len() != k || want.iter().any(|w| !ids.contains(&w.0)) {
                        touched_rows += 1;
                    }
                    assert_eq!(
                        got.iter().map(|g| g.0).collect::<Vec<_>>(),
                        want.iter().map(|w| w.0).collect::<Vec<_>>(),
                        "{prune:?}, row {row} of {n_rows}: picks {ids:?}"
                    );
                    for ((_, got), (expert, want)) in got.iter().zip(&want) {
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs().max(1e-3),
                            "{prune:?}, row {row} of {n_rows}, expert {expert}: {got} against {want}"
                        );
                    }
                }
                let missing = groups.iter().filter(|g| g.slot.is_none()).count();
                assert_eq!(parsed.n_missing(), missing);
            }
            assert!(touched_rows > 0, "the rules touched nothing in {n_rows} rows");
        }
    }
}

/// The experts add up with the weights a router of any form gives.
#[test]
fn experts_are_weighed_by_a_router_of_any_form() {
    let Some(gpus) = gpus() else { return };
    for (i, form) in router_forms().into_iter().enumerate().skip(1) {
        let seed = 60 + i as u64;
        let layer = with_router(synthetic_layer(GgmlType::IQ2_S, seed), form, seed);
        check_layer_of_types(gpus, &layer, 70 + i as u64, &[1, 3, 8]);
    }
}

#[test]
fn experts_match_the_reference_on_generated_blocks() {
    let Some(gpus) = gpus() else { return };
    for (i, gate_ty) in
        [GgmlType::IQ2_S, GgmlType::IQ2_XXS, GgmlType::IQ1_M].into_iter().enumerate()
    {
        let layer = synthetic_layer(gate_ty, 100 + i as u64);
        let mut rng = Rng(0x9e3779b97f4a7c15 + i as u64);
        for n_rows in [1u32, 2, 3, 4, 5, 8] {
            let n = layer.shape.n_embd as usize;
            let mut x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
            if n_rows == 5 {
                // Rows that pick the same experts: one group, several rows.
                let (first, rest) = x.split_at_mut(n);
                rest[..n].copy_from_slice(first);
                rest[2 * n..3 * n].iter_mut().zip(first.iter()).for_each(|(r, f)| *r = *f * 0.5);
            }
            for gpu in gpus {
                for known_groups in [true, false] {
                    let run = run_layer(gpu, &layer, &x, n_rows, known_groups);
                    let dev = check_run(&layer, &x, n_rows, &run);
                    assert_close(&layer, &gpu.device, n_rows, &dev);
                }
            }
        }
    }
}

/// Every activation with every weight type, as the pair and as down: the same checks as for
/// SwiGLU. An expert without a gate is two halves of its up matrix, which differ, so hidden
/// values in the place of the other half's show at once.
#[test]
fn experts_of_every_activation_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let mut pairs: Vec<(GgmlType, GgmlType)> = Vec::new();
    for ty in ExpertShape::types() {
        pairs.push((ty, GgmlType::Q8_0));
        pairs.push((GgmlType::Q4_0, ty));
    }
    for activation in activations_of_models() {
        for (i, (pair_ty, down_ty)) in pairs.iter().enumerate() {
            let layer = synthetic_layer_in(*pair_ty, *down_ty, activation, 700 + i as u64);
            check_layer_of_types(gpus, &layer, 0x2545f4914f6cdd1d + i as u64, &[1, 2, 4, 8]);
        }
    }
}

fn check_layer_of_types(gpus: &[Gpu], layer: &Layer<'_>, seed: u64, rows: &[u32]) {
    layer.shape.check().expect("a shape the kernels take");
    let mut rng = Rng(seed);
    let n = layer.shape.n_embd as usize;
    for &n_rows in rows {
        let mut x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        if n_rows == 5 {
            let (first, rest) = x.split_at_mut(n);
            rest[..n].copy_from_slice(first);
        }
        for gpu in gpus {
            let run = run_layer(gpu, layer, &x, n_rows, false);
            assert!(run.out.iter().all(|v| v.is_finite()), "{}: an output is NaN", layer.name);
            let dev = check_run(layer, &x, n_rows, &run);
            assert_close(layer, &gpu.device, n_rows, &dev);
        }
    }
}

/// Every weight type as the type of gate and up (with down as Q2_0) and as the type of down
/// (with gate and up as IQ2_S), and a few pairs of other types.
#[test]
fn experts_of_every_weight_type_match_the_reference() {
    let Some(gpus) = gpus() else { return };
    let mut pairs: Vec<(GgmlType, GgmlType)> = Vec::new();
    for ty in ExpertShape::types() {
        pairs.push((ty, GgmlType::Q2_0));
        pairs.push((GgmlType::IQ2_S, ty));
    }
    pairs.extend([
        (GgmlType::Q4_K, GgmlType::Q4_K),
        (GgmlType::F16, GgmlType::BF16),
        (GgmlType::Q8_0, GgmlType::Q6_K),
        (GgmlType::TQ1_0, GgmlType::IQ1_S),
    ]);
    for (i, (gate_ty, down_ty)) in pairs.into_iter().enumerate() {
        let layer = synthetic_layer_of(gate_ty, down_ty, 300 + i as u64);
        check_layer_of_types(gpus, &layer, 0x9e3779b97f4a7c15 + i as u64, &[1, 5, 8]);
    }
}

/// The widths of the two models' experts: Flash-Next's rows of 2560 values for gate and up and
/// of 640 for down (768 for a type of down whose blocks of 256 values do not divide 640), and
/// the 35B's 2048 and 512.
fn wide_shape(gate_ty: GgmlType, down_ty: GgmlType, n_embd: u32) -> ExpertShape {
    let n_ff = match n_embd {
        2560 if 640 % down_ty.block_values() == 0 => 640,
        2560 => 768,
        _ => 512,
    };
    ExpertShape { n_embd, n_ff, n_experts: 12, top_k: 2, gate_ty, down_ty, form: ExpertForm::PLAIN }
}

/// Every weight type at the widths of both models' experts, as the type of gate and up and as
/// the type of down.
#[test]
fn experts_of_every_weight_type_match_the_reference_at_real_widths() {
    let Some(gpus) = gpus() else { return };
    for (i, ty) in ExpertShape::types().enumerate() {
        for (gate_ty, down_ty) in [(ty, GgmlType::Q2_0), (GgmlType::IQ2_S, ty)] {
            for n_embd in [2560, 2048] {
                let shape = wide_shape(gate_ty, down_ty, n_embd);
                let name = format!("{gate_ty} and {down_ty}, {} x {}", shape.n_embd, shape.n_ff);
                let layer = layer_of(name, shape, 700 + i as u64, &mut random_blocks_of_one_size);
                check_layer_of_types(gpus, &layer, 0x2545f4914f6cdd1d + i as u64, &[1, 4, 8]);
            }
        }
    }
}

/// `ARES_TEST_GGUF=<any model file>`: the blocks of the file's tensors as experts.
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
            let shape = wide_shape(gate_ty, down_ty, 2560);
            let name = format!("real blocks of {ty} as {gate_ty} and {down_ty}");
            let layer = layer_of(name, shape, 900 + i as u64, &mut blocks_of(ty, data));
            check_layer_of_types(gpus, &layer, 0x853c49e6748fea9b + i as u64, &[1, 8]);
        }
    }
}

/// A row's output is the same bits alone and in a step of 2, 3, 4 or 8 rows: the kernels for up
/// to 2, 4 and 8 rows against the one for a row.
#[test]
fn a_row_gets_the_same_bits_alone_and_in_a_batch() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_S, GgmlType::IQ2_XXS, GgmlType::Q4_K] {
        let wide = layer_of(
            format!("{gate_ty} and Q8_0 at Flash-Next's widths"),
            ExpertShape { n_experts: 12, top_k: 4, ..wide_shape(gate_ty, GgmlType::Q8_0, 2560) },
            22,
            &mut random_blocks_of_one_size,
        );
        for layer in [synthetic_layer(gate_ty, 21), wide] {
            let n = layer.shape.n_embd as usize;
            let mut rng = Rng(99);
            let x: Vec<f32> = (0..8 * n).map(|_| rng.activation()).collect();
            for gpu in gpus {
                let alone: Vec<Vec<f32>> = (0..8)
                    .map(|row| run_layer(gpu, &layer, &x[row * n..(row + 1) * n], 1, true).out)
                    .collect();
                for n_rows in [2u32, 3, 4, 8] {
                    let batch = run_layer(gpu, &layer, &x[..n_rows as usize * n], n_rows, false);
                    for (row, alone) in alone.iter().enumerate().take(n_rows as usize) {
                        assert_eq!(
                            *alone,
                            batch.out[row * n..(row + 1) * n],
                            "{}: row {row} of {n_rows}",
                            layer.name
                        );
                    }
                }
            }
        }
    }
}

/// The host computes an expert the router found missing: it claims the expert's group and
/// delivers its sums before the launch. The kernels leave the group out and add the sums; the
/// result equals the run with the expert in a slot, to f32 rounding of the order the sums are
/// added in. An expert that never comes (no slot, no claim) leaves NaN in exactly the rows that
/// picked it, after a bounded wait.
#[test]
fn a_claimed_expert_comes_from_the_host_and_a_lost_one_poisons_its_rows() {
    let Some(gpus) = gpus() else { return };
    let layer = synthetic_layer(GgmlType::IQ2_S, 61);
    let shape = &layer.shape;
    let n = shape.n_embd as usize;
    let n_rows = 3u32;
    let mut rng = Rng(62);
    let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
    for gpu in gpus {
        let full = run_layer(gpu, &layer, &x, n_rows, false);
        let record = RouteRecord::parse(&full.record, shape.top_k, n_rows).unwrap();
        let groups: Vec<_> = record.groups().collect();
        // The host takes the first group: its sums from the device's own run of it alone.
        let host_group = 0usize;
        let taken = groups[host_group];
        let rig = Rig::with_host(gpu, &layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
        let routed = rig.route(shape, &x, n_rows, 77);
        assert_eq!(routed, full.record, "the same rows route the same");
        for (i, group) in groups.iter().enumerate() {
            if i != host_group {
                rig.put_expert(shape, i as u32, &(layer.expert)(group.expert));
                rig.set_entry(group.expert, i as i32);
            }
        }
        // What the host computes for the taken expert: the full run less the run without it.
        let without = {
            let skip = Rig::new(gpu, &layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
            skip.route(shape, &x, n_rows, 77);
            for (i, group) in groups.iter().enumerate() {
                if i != host_group {
                    skip.put_expert(shape, i as u32, &(layer.expert)(group.expert));
                    skip.set_entry(group.expert, i as i32);
                }
            }
            // A zero matrix in the taken expert's slot: it contributes nothing.
            let zero = [
                vec![0u8; shape.pair_bytes().unwrap() as usize],
                vec![0u8; shape.pair_bytes().unwrap() as usize],
                vec![0u8; shape.down_bytes().unwrap() as usize],
            ];
            let slot = groups.len() as u32;
            skip.put_expert(shape, slot, &zero);
            skip.set_entry(taken.expert, slot as i32);
            skip.enqueue_experts(shape, n_rows, None);
            skip.stream.synchronize().unwrap();
            skip.read_out(shape, n_rows).1
        };
        let sums: Vec<f32> = full.out.iter().zip(&without).map(|(f, w)| f - w).collect();
        let host = rig.host.as_ref().unwrap();
        host.write(HostShare::SUM_OFFSET, &f32_bytes(&sums)).unwrap();
        host.write(HostShare::DONE_OFFSET, &HostShare::mark(77).to_le_bytes()).unwrap();
        host.write(HostShare::claim_offset(host_group as u32), &HostShare::mark(77).to_le_bytes())
            .unwrap();
        rig.enqueue_experts(shape, n_rows, None);
        rig.stream.synchronize().unwrap();
        let (_, out) = rig.read_out(shape, n_rows);
        let err: f32 = out.iter().zip(&full.out).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let scale: f32 = full.out.iter().map(|v| v.abs()).fold(0.0, f32::max);
        assert!(err <= 1e-5 * scale, "with the host's share: off by {err} of {scale}");

        // Lost: no slot, no claim, and the default wait, which ends at once.
        let lost = Rig::new(gpu, &layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
        assert_eq!(lost.experts.max_polls(), EXPERT_DEFAULT_POLLS);
        lost.route(shape, &x, n_rows, 78);
        for (i, group) in groups.iter().enumerate() {
            if i != host_group {
                lost.put_expert(shape, i as u32, &(layer.expert)(group.expert));
                lost.set_entry(group.expert, i as i32);
            }
        }
        lost.enqueue_experts(shape, n_rows, None);
        lost.stream.synchronize().unwrap();
        let (_, out) = lost.read_out(shape, n_rows);
        for row in 0..n_rows as usize {
            let wanted = taken.rows >> row & 1 == 1;
            let row_out = &out[row * n..(row + 1) * n];
            assert_eq!(
                row_out.iter().all(|v| v.is_nan()),
                wanted,
                "row {row}: NaN exactly where the lost expert was picked"
            );
            if !wanted {
                assert!(row_out.iter().all(|v| v.is_finite()));
            }
        }
    }
}
