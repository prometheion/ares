//! Tests of the kernels of the mixture of experts (`ExpertKernels`).
//!
//! They open the GPUs, so they run only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-cuda --test experts -- --test-threads=1 --nocapture
//! ```
//!
//! `ARES_TEST_GGUF=<first part of Qwen3.8-Flash-Next>` adds the check on the
//! real routers and expert tensors of one layer of each type the file has
//! (gate and up as IQ2_S, IQ2_XXS and IQ1_M; down is Q2_0 everywhere). Every other
//! weight type is checked on generated blocks.
//!
//! What is checked, against `ares_quant` as the exact arithmetic:
//!
//! - *The router*: each row's picks and weights equal the reference's
//!   softmax and top K, with equal values in the order of the index.
//! - *The experts compute what they say* (tight): the hidden values the
//!   device quantized equal `silu(gate x^) * (up x^)` of the exact weights and
//!   the dequantized activations `x^` to within their own rounding step, and
//!   the output equals the exact weighted sum of `down h^` over the device's
//!   own quantized hidden values `h^`, to f32 rounding.
//! - *Quantizing costs little* (loose): the output is close to the exact
//!   layer on the unquantized activations. The deviation is printed, so that
//!   a change that makes it worse is noticed.
//! - *A missing expert is waited for on the device* and the result is the
//!   same bits as when it was there from the start.

use std::collections::BTreeMap;

use ares_core::GgmlType;
use ares_cuda::{
    Activation, BiasOn, Device, DeviceBuffer, DevicePtr, Event, ExpertChoice, ExpertForm,
    ExpertKernels, ExpertSample, ExpertShape, FarExpert, HostShare, Kernels, NearEntry,
    PinnedBuffer, PredictedList, PrefillPath, Prune, PruneLayer, PruneRule, PruneWeights,
    RouteRecord, RouterForm, Score, Stream, Vendor, hidden_position,
};
use ares_quant::act;
use common::blocks::{blocks_of, random_blocks_of_one_size, real_blocks};
use common::{Rng, bytes_f32, f32_bytes, gpus};

mod common;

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

/// A layer with gate and up of `gate_ty` and down of `down_ty`: rows of 512 values for
/// gate and up, and for down of 128 or of the type's block if that is larger.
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
struct Rig {
    stream: Stream,
    kernels: Kernels,
    experts: ExpertKernels,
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
    /// The layer's experts readable in RAM (`FarExpert`), for the tests that read them there.
    far: Option<DeviceBuffer>,
    /// The layer's host share, for the tests in which the host computes,
    /// and what the host sends through: a stream and pinned memory.
    host: Option<DeviceBuffer>,
    reply: Option<(Stream, PinnedBuffer)>,
}

impl Rig {
    /// A rig whose experts may be claimed by the host.
    fn with_host(device: &Device, layer: &Layer<'_>, n_rows: u32, n_slots: u64) -> Self {
        let mut rig = Self::new(device, layer, n_rows, n_slots);
        let bytes = layer.shape.host_share_bytes(n_rows);
        let host = DeviceBuffer::new(device, bytes).unwrap();
        host.write(0, &vec![0u8; bytes as usize]).unwrap();
        rig.host = Some(host);
        rig.reply = Some((
            Stream::new(device, 0).unwrap(),
            PinnedBuffer::new(device, 20 + bytes as usize).unwrap(),
        ));
        rig
    }

    /// The host's side of a step: claims `groups` of the record with
    /// `token`. Like everything the host sends while a step runs, the words
    /// go from pinned memory on a stream of their own: a synchronous copy
    /// would wait for the very kernels that wait for it, and so would
    /// freeing pinned memory, which is why the rig keeps both for its
    /// lifetime. `cell` is the word of the staging memory to send from (0 to
    /// 3), one per call, so that no call rewrites what a copy may still read.
    fn claim(&self, token: u32, groups: &[u32], cell: usize) {
        let host = self.host.as_ref().unwrap();
        let (reply, staging) = self.reply.as_ref().unwrap();
        // SAFETY: the pinned word lives as long as the rig, nothing else
        // writes it, and every claim word is inside the share.
        unsafe {
            let word = staging.as_ptr().add(4 * cell).cast_mut();
            std::ptr::copy_nonoverlapping(HostShare::mark(token).to_le_bytes().as_ptr(), word, 4);
            for group in groups {
                reply
                    .copy_from_host(host.ptr().offset(HostShare::claim_offset(*group)), word, 4)
                    .unwrap();
            }
        }
    }

    /// Delivers `sums` for the record with `token`: the sums, then the mark.
    fn deliver(&self, token: u32, sums: &[f32]) {
        let host = self.host.as_ref().unwrap();
        let (reply, staging) = self.reply.as_ref().unwrap();
        let bytes = f32_bytes(sums);
        // SAFETY: the pinned bytes (behind the four claim words) live as
        // long as the rig, and both ranges are inside the share.
        unsafe {
            let base = staging.as_ptr().add(16).cast_mut();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(4), bytes.len());
            std::ptr::copy_nonoverlapping(HostShare::mark(token).to_le_bytes().as_ptr(), base, 4);
            reply
                .copy_from_host(host.ptr().offset(HostShare::SUM_OFFSET), base.add(4), bytes.len())
                .unwrap();
            reply.copy_from_host(host.ptr().offset(HostShare::DONE_OFFSET), base, 4).unwrap();
        }
    }

    fn new(device: &Device, layer: &Layer<'_>, n_rows: u32, n_slots: u64) -> Self {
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
            stream: Stream::new(device, 0).unwrap(),
            kernels: Kernels::load(device).unwrap(),
            experts: ExpertKernels::load(device).unwrap(),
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
            pool: DeviceBuffer::new(device, n_slots * shape.slot_bytes().unwrap()).unwrap(),
            far: None,
            host: None,
            reply: None,
        }
    }

    /// Where the router's bias is, if it has one.
    fn bias_at(&self) -> Option<DevicePtr> {
        self.bias.as_ref().map(DeviceBuffer::ptr)
    }

    /// Quantizes the rows and routes them; returns the record.
    fn route(&self, shape: &ExpertShape, x: &[f32], n_rows: u32, token: u32) -> Vec<u8> {
        self.x.write(0, &f32_bytes(x)).unwrap();
        // SAFETY: the buffers were sized for this shape and number of rows.
        unsafe {
            self.kernels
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
        // SAFETY: the buffers were sized for this shape and number of rows,
        // and the table names slots of the pool that hold the experts.
        unsafe {
            self.experts
                .experts(
                    &self.stream,
                    shape,
                    self.pool.ptr(),
                    self.table.ptr(),
                    self.far.as_ref().map(DeviceBuffer::ptr),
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

/// Routes `x` and computes the experts, with every picked expert in a slot
/// (slots in a scrambled order, so that a slot is never the expert's number).
fn run_layer(device: &Device, layer: &Layer<'_>, x: &[f32], n_rows: u32, groups: bool) -> Run {
    run_layer_as(device, layer, x, n_rows, groups, ExpertChoice::DEFAULT)
}

/// [`run_layer`] with the kernels `choice` names.
fn run_layer_as(
    device: &Device,
    layer: &Layer<'_>,
    x: &[f32],
    n_rows: u32,
    groups: bool,
    choice: ExpertChoice,
) -> Run {
    let shape = &layer.shape;
    let rig = Rig::new(device, layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
    rig.experts.keep_choice(shape, choice);
    let record = rig.route(shape, x, n_rows, 77);
    let slots = load_experts(&rig, layer, &record, n_rows);
    rig.enqueue_experts(shape, n_rows, groups.then_some(slots.len() as u32));
    rig.stream.synchronize().unwrap();
    let (mut hidden, out) = rig.read_out(shape, n_rows);
    order_hidden(shape, n_rows, &mut hidden, rig.experts.hidden_order(shape));
    Run { record, hidden, out, slots }
}

/// Loads the experts `record` picks into slots of `rig`, in a scrambled order so that a slot is
/// never the expert's number, and returns the slot of each.
fn load_experts(rig: &Rig, layer: &Layer<'_>, record: &[u8], n_rows: u32) -> BTreeMap<u32, u32> {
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

/// The hidden codes in the order of their values: the down kernel of Q2_0 reads them in the
/// order of its fields.
fn order_hidden(shape: &ExpertShape, n_rows: u32, hidden: &mut [u8], order: u32) {
    let codes = (shape.top_k * n_rows * shape.n_ff) as usize;
    let stored = hidden[..codes].to_vec();
    for (at, code) in hidden[..codes].iter_mut().enumerate() {
        let (group, j) = (at / 32, at as u32 % 32);
        *code = stored[group * 32 + hidden_position(order, j) as usize];
    }
}

/// The deviations of a run from the references.
struct Deviation {
    /// Largest difference of a hidden value from the reference on the
    /// dequantized activations, in units of the value's own rounding step.
    hidden_steps: f64,
    /// rms of (device - exact sum of down h^ over the device's h^) / rms of that sum.
    tight: f64,
    /// rms of (device - exact layer) / rms of the exact layer.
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

            // Tight, stage 1: the device's hidden values against the same
            // formula on the dequantized activations.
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
                // The value was rounded to a multiple of d: half a step, and
                // the f32 rounding of the sums on top.
                let step = f64::from(d).max(1e-12);
                let steps = ((f64::from(*h) - want).abs() - 1e-4 * want.abs()) / step;
                // A maximum drops what is not a number.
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
    for device in gpus {
        let rig = Rig::new(device, &layer, 3, 1);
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

/// The router of a layer of many experts, as Flash-Next's 512 with ten picks: more warps in
/// the selection's block than picks, so that it ranks only the candidates at or above the
/// tenth largest of the warps' maxima (`ares_expert_rank` in `kernels/expert_router.cuh`).
/// Experts i, i + 160 and i + 320 have the same router row, so equal probabilities lie in
/// different warps and the picks end inside such a run; with a router of zeros every expert
/// has the same probability and every thread is a candidate.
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
            for device in gpus {
                let rig = Rig::new(device, layer, n_rows, 1);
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
                for device in gpus {
                    let rig = Rig::new(device, &layer, n_rows, 1);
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
        for device in gpus {
            let rig = Rig::new(device, &layer, n_rows, 1);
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
        for device in gpus {
            let rig = Rig::new(device, &layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
            let record = rig.route(shape, &x_router, n_rows, 77);
            check_route(&layer, &x_router, n_rows, &record);
            let slots = load_experts(&rig, &layer, &record, n_rows);
            // The router's activations were wider: quantize the experts' own width for them.
            rig.x.write(0, &f32_bytes(&x_expert)).unwrap();
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                rig.kernels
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
            let (mut hidden, out) = rig.read_out(shape, n_rows);
            order_hidden(shape, n_rows, &mut hidden, rig.experts.hidden_order(shape));
            let run = Run { record, hidden, out, slots };
            let dev = check_experts(&layer, &x_expert, n_rows, &run);
            assert_close(&layer, device, n_rows, &dev);
        }
    }
}

#[test]
fn the_routers_of_later_layers_predict_what_they_would_pick() {
    let Some(gpus) = gpus() else { return };
    let next = synthetic_layer(GgmlType::IQ2_S, 31);
    let after = synthetic_layer(GgmlType::IQ2_S, 32);
    predict_on(gpus, &next, &after);
    // As many experts and picks as Flash-Next: the ranks among candidates (`ares_rank_top`).
    let shape = ExpertShape { n_embd: 512, n_ff: 128, n_experts: 512, top_k: 10, ..next.shape };
    let next = layer_of("many experts".into(), shape, 33, &mut random_blocks_of_one_size);
    let after = layer_of("many experts".into(), shape, 34, &mut random_blocks_of_one_size);
    predict_on(gpus, &next, &after);
    for form in router_forms().into_iter().skip(1) {
        let layer = |seed| with_router(synthetic_layer(GgmlType::IQ2_S, seed), form, seed);
        predict_on(gpus, &layer(35), &layer(36));
    }
}

/// What `the_routers_of_later_layers_predict_what_they_would_pick` checks, for two layers of
/// one shape.
fn predict_on(gpus: &[Device], next: &Layer<'_>, after: &Layer<'_>) {
    let shape = next.shape;
    let n = shape.n_embd as usize;
    let mut rng = Rng(17);
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for device in gpus {
            let rig = Rig::new(device, next, n_rows, 1);
            let second = DeviceBuffer::new(device, shape.router_bytes()).unwrap();
            second.write(0, &f32_bytes(&after.router)).unwrap();
            // The second router's bias is its layer's, not the next layer's.
            let second_bias = after.bias.as_ref().map(|bias| {
                let buffer = DeviceBuffer::new(device, 4 * bias.len() as u64).unwrap();
                buffer.write(0, &f32_bytes(bias)).unwrap();
                buffer
            });
            let second_bias_at = second_bias.as_ref().map(DeviceBuffer::ptr);
            let list_bytes = shape.predict_list_bytes(n_rows);
            let lists = DeviceBuffer::new(device, 2 * list_bytes).unwrap();
            let logits = DeviceBuffer::new(device, 2 * shape.logits_bytes(n_rows)).unwrap();
            // The router of the next layer routes the rows itself as well: its prediction
            // must name what it picks.
            let record = rig.route(&shape, &x, n_rows, 5);
            let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                rig.experts
                    .predict(
                        &rig.stream,
                        &shape,
                        &[(rig.router.ptr(), rig.bias_at()), (second.ptr(), second_bias_at)],
                        rig.act.ptr(),
                        logits.ptr(),
                        lists.ptr(),
                        list_bytes,
                        n_rows,
                        99,
                    )
                    .unwrap();
            }
            rig.stream.synchronize().unwrap();
            let mut host = vec![0u8; 2 * list_bytes as usize];
            lists.read(0, &mut host).unwrap();
            for (d, layer) in [next, after].into_iter().enumerate() {
                let bytes = &host[d * list_bytes as usize..(d + 1) * list_bytes as usize];
                assert!(PredictedList::parse(bytes, 98).is_none(), "a list of another step");
                let list = PredictedList::parse(bytes, 99).expect("a list of this step");
                // The reference: every expert some row picks, by its best rank, then number.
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
                assert_eq!(got, want, "router {d}, {n_rows} rows on {}", device.info().name);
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
            // One router alone.
            // SAFETY: as above.
            unsafe {
                rig.experts
                    .predict(
                        &rig.stream,
                        &shape,
                        &[(second.ptr(), second_bias_at)],
                        rig.act.ptr(),
                        logits.ptr(),
                        lists.ptr(),
                        list_bytes,
                        n_rows,
                        100,
                    )
                    .unwrap();
            }
            rig.stream.synchronize().unwrap();
            lists.read(0, &mut host).unwrap();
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

fn route_many_rows(gpus: &[Device], layer: &Layer<'_>) {
    let shape = &layer.shape;
    let (n, k) = (shape.router_width() as usize, shape.top_k as usize);
    let mut rng = Rng(9);
    for n_rows in [9u32, 17, 70] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for device in gpus {
            let rig = Rig::new(device, layer, n_rows, 1);
            rig.x.write(0, &f32_bytes(&x)).unwrap();
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                let quantize = rig.kernels.quantize_activations(
                    &rig.stream,
                    rig.x.ptr(),
                    rig.act.ptr(),
                    shape.router_width(),
                    n_rows,
                );
                assert!(quantize.is_err(), "the decode quantization takes eight rows");
                rig.kernels
                    .prepare_prefill_activations(
                        &rig.stream,
                        PrefillPath::Int8,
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

/// What a pruned row computes by the rules of `kernels/expert_router.cuh`, from the
/// router's picks and weights (`ids`, `weights`, as the record has them), every expert's
/// probability, which experts are in a tier, and each expert's list of most similar ones:
/// (expert, weight) in rank order.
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

/// A drafter's layer routes by its slot table: `present` marks the experts with a slot, the
/// pruning with rule skip leaves out the others and renormalises the rest, and `count_picks`
/// counts every pick of the router, computed or not.
#[test]
fn a_drafters_router_leaves_out_what_has_no_slot_and_counts_every_pick() {
    let Some(gpus) = gpus() else { return };
    let layer = synthetic_layer(GgmlType::IQ2_S, 31);
    let shape = &layer.shape;
    let (n, e) = (shape.n_embd as usize, shape.n_experts as usize);
    let mut rng = Rng(91);
    // About a third of the experts have a slot.
    let slot_of: Vec<i32> =
        (0..e).map(|x| if rng.next().is_multiple_of(3) { x as i32 } else { -1 }).collect();
    let cached: Vec<bool> = slot_of.iter().map(|s| *s >= 0).collect();
    let prune = Prune { weights: PruneWeights::Renormalise, ..Prune::new(PruneRule::Skip, 0) };
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for device in gpus {
            let rig = Rig::new(device, &layer, n_rows, 1);
            let plain = rig.route(shape, &x, n_rows, 5);
            let table: Vec<u8> = slot_of.iter().flat_map(|s| s.to_le_bytes()).collect();
            rig.table.write(0, &table).unwrap();
            let present = DeviceBuffer::new(device, e as u64).unwrap();
            let counts = DeviceBuffer::new(device, 4 * e as u64).unwrap();
            counts.write(0, &vec![0u8; 4 * e]).unwrap();
            let layer_at =
                PruneLayer { cached: present.ptr(), near: DevicePtr::NULL, near_count: 0 };
            // SAFETY: the buffers were sized for this shape and number of rows.
            unsafe {
                rig.experts
                    .present(&rig.stream, rig.table.ptr(), present.ptr(), shape.n_experts)
                    .unwrap();
                rig.kernels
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
                        &prune,
                        &layer_at,
                    )
                    .unwrap();
                // Twice: the counts add up.
                for _ in 0..2 {
                    rig.experts
                        .count_picks(&rig.stream, shape, rig.record.ptr(), counts.ptr(), n_rows)
                        .unwrap();
                }
            }
            rig.stream.synchronize().unwrap();
            let mut marks = vec![0u8; e];
            present.read(0, &mut marks).unwrap();
            assert_eq!(marks, cached.iter().map(|c| u8::from(*c)).collect::<Vec<_>>());
            let mut record = vec![0u8; shape.record_bytes(n_rows) as usize];
            rig.record.read(0, &mut record).unwrap();
            let parsed = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
            let plain = RouteRecord::parse(&plain, shape.top_k, n_rows).unwrap();
            let mut want_counts = vec![0u32; e];
            let groups: Vec<_> = parsed.groups().collect();
            assert_eq!(parsed.n_missing(), 0, "a drafter's step waits for nothing");
            for row in 0..n_rows as usize {
                let ids: Vec<u32> = parsed.ids(row).collect();
                assert_eq!(ids, plain.ids(row).collect::<Vec<_>>(), "the router's picks");
                for id in &ids {
                    want_counts[*id as usize] += 2;
                }
                let weights: Vec<f32> = parsed.weights(row).collect();
                let (score, choice, _) = reference_route(&layer, &x[row * n..(row + 1) * n]);
                let near: Vec<Vec<NearEntry>> = vec![Vec::new(); e];
                let mut want =
                    reference_prune(shape, &prune, &ids, &weights, &score, &choice, &cached, &near);
                want.sort_by_key(|w| w.0);
                let got: Vec<(u32, f32)> = groups
                    .iter()
                    .filter(|g| g.rows >> row & 1 == 1)
                    .map(|g| (g.expert, g.weight[row]))
                    .collect();
                assert!(got.iter().all(|(expert, _)| cached[*expert as usize]), "{got:?}");
                assert_eq!(
                    got.iter().map(|g| g.0).collect::<Vec<_>>(),
                    want.iter().map(|w| w.0).collect::<Vec<_>>(),
                    "row {row} of {n_rows}: picks {ids:?}"
                );
                let sum: f32 = got.iter().map(|g| g.1).sum();
                assert!(got.is_empty() || (sum - 1.0).abs() < 1e-4, "renormalised: {sum}");
            }
            let mut read = vec![0u8; 4 * e];
            counts.read(0, &mut read).unwrap();
            let got_counts: Vec<u32> =
                read.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            assert_eq!(got_counts, want_counts, "{n_rows} rows");
        }
    }
}

#[test]
fn a_pruned_router_computes_what_its_rule_says() {
    let Some(gpus) = gpus() else { return };
    for form in router_forms() {
        prune_by_every_rule(gpus, &with_router(synthetic_layer(GgmlType::IQ2_S, 31), form, 31));
    }
}

fn prune_by_every_rule(gpus: &[Device], layer: &Layer<'_>) {
    let shape = &layer.shape;
    let (n, k, e) = (shape.n_embd as usize, shape.top_k as usize, shape.n_experts as usize);
    let mut rng = Rng(77);
    // Every other expert or so is in a tier; each expert's list of similar
    // ones is six others with falling closeness.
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
    // Every expert in a tier: nothing is touched.
    let all = vec![1u8; e];
    for n_rows in [1u32, 3, 8] {
        let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        for device in gpus {
            let rig = Rig::new(device, layer, n_rows, 1);
            let plain = rig.route(shape, &x, n_rows, 5);
            let tables = DeviceBuffer::new(device, (2 * e + near_bytes.len()) as u64).unwrap();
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
                    rig.kernels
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
                assert_eq!(
                    route(prune, e as u64),
                    plain,
                    "{prune:?}, {n_rows} rows, all in a tier"
                );
            }
            let mut touched_rows = 0;
            for prune in &dials {
                let record = route(prune, 0);
                let parsed = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
                let plain = RouteRecord::parse(&plain, shape.top_k, n_rows).unwrap();
                let groups: Vec<_> = parsed.groups().collect();
                assert!(groups.windows(2).all(|w| w[0].expert < w[1].expert));
                for row in 0..n_rows as usize {
                    // The record keeps the router's picks.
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
                let pairs: u32 = groups.iter().map(|g| g.rows.count_ones()).sum();
                let missing = groups.iter().filter(|g| g.slot.is_none()).count();
                assert_eq!(parsed.n_missing(), missing);
                assert!(pairs <= n_rows * shape.top_k);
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
        // 3 and 4 rows run the kernels for up to 4 rows.
        for n_rows in [1u32, 2, 3, 4, 5, 8] {
            let n = layer.shape.n_embd as usize;
            let mut x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
            if n_rows == 5 {
                // Rows that pick the same experts: one group, several rows.
                let (first, rest) = x.split_at_mut(n);
                rest[..n].copy_from_slice(first);
                rest[2 * n..3 * n].iter_mut().zip(first.iter()).for_each(|(r, f)| *r = *f * 0.5);
            }
            for device in gpus {
                for known_groups in [true, false] {
                    let run = run_layer(device, &layer, &x, n_rows, known_groups);
                    let dev = check_run(&layer, &x, n_rows, &run);
                    assert_close(&layer, device, n_rows, &dev);
                }
            }
        }
    }
}

/// Every weight type as the type of gate and up (with down as Q2_0) and as the type of
/// down (with gate and up as IQ2_S), and a few pairs of other types: the same checks as on
/// the types of the model the kernels were written for.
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

/// Runs `layer` with steps of `rows` rows on every device and holds the result to the
/// bounds of the types the kernels were written for.
fn check_layer_of_types(gpus: &[Device], layer: &Layer<'_>, seed: u64, rows: &[u32]) {
    layer.shape.check().expect("a shape the kernels take");
    let mut rng = Rng(seed);
    let n = layer.shape.n_embd as usize;
    for &n_rows in rows {
        let mut x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
        if n_rows == 5 {
            // Rows that pick the same experts: one group, several rows.
            let (first, rest) = x.split_at_mut(n);
            rest[..n].copy_from_slice(first);
        }
        for device in gpus {
            let run = run_layer(device, layer, &x, n_rows, false);
            assert!(
                run.out.iter().all(|v| v.is_finite()),
                "{}: an output is not a number",
                layer.name
            );
            let dev = check_run(layer, &x, n_rows, &run);
            assert_close(layer, device, n_rows, &dev);
        }
    }
}

/// The widths of an expert of the model the kernels were written for: rows of 2560 values
/// for gate and up, and of 640 for down, or 768 for a type of down whose blocks of 256
/// values do not divide 640.
fn wide_shape(gate_ty: GgmlType, down_ty: GgmlType) -> ExpertShape {
    let n_ff = if 640 % down_ty.block_values() == 0 { 640 } else { 768 };
    ExpertShape {
        n_embd: 2560,
        n_ff,
        n_experts: 12,
        top_k: 2,
        gate_ty,
        down_ty,
        form: ExpertForm::PLAIN,
    }
}

/// Every weight type at the widths of a real expert, as the type of gate and up and as the
/// type of down: rows of many blocks, and row lengths in bytes that are not multiples of
/// 16 for most types.
#[test]
fn experts_of_every_weight_type_match_the_reference_at_real_widths() {
    let Some(gpus) = gpus() else { return };
    for (i, ty) in ExpertShape::types().enumerate() {
        for (gate_ty, down_ty) in [(ty, GgmlType::Q2_0), (GgmlType::IQ2_S, ty)] {
            let shape = wide_shape(gate_ty, down_ty);
            let name = format!("{gate_ty} and {down_ty}, {} x {}", shape.n_embd, shape.n_ff);
            let layer = layer_of(name, shape, 700 + i as u64, &mut random_blocks_of_one_size);
            check_layer_of_types(gpus, &layer, 0x2545f4914f6cdd1d + i as u64, &[1, 4, 8]);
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
            check_layer_of_types(gpus, &layer, 0x853c49e6748fea9b + i as u64, &[1, 8]);
        }
    }
}

/// A row's output is the same bits alone and in a step of 2, 3, 4 or 8 rows: the kernels for
/// up to 2, 4 and 8 rows (3 rows run the one for 4 with a row idle) against the one for a
/// row. Every form of gate and up (IQ2_S the plain one, IQ2_XXS and IQ1_M the whole-row one)
/// and down of Q2_0 in its fields, on a small layer, at the widths of the made-up model of
/// `ares-model`'s runtime tests (rows of one block of Q2_0) and at the model's widths (where
/// the down kernel has idle lanes and a partial last segment, and the 12 experts make rows of
/// a step share groups).
#[test]
fn a_row_gets_the_same_bits_alone_and_in_a_batch() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_S, GgmlType::IQ2_XXS, GgmlType::IQ1_M] {
        let made_up = ExpertShape {
            n_embd: 256,
            n_ff: 64,
            n_experts: 48,
            top_k: 3,
            gate_ty,
            down_ty: GgmlType::Q2_0,
            form: ExpertForm::PLAIN,
        };
        let made_up = layer_of(
            format!("{gate_ty} and Q2_0, 256 x 64"),
            made_up,
            23,
            &mut random_blocks_of_one_size,
        );
        for layer in [synthetic_layer(gate_ty, 21), made_up, wide_layer(gate_ty, 22)] {
            let n = layer.shape.n_embd as usize;
            let mut rng = Rng(99);
            let x: Vec<f32> = (0..8 * n).map(|_| rng.activation()).collect();
            for device in gpus {
                let alone: Vec<Vec<f32>> = (0..8)
                    .map(|row| run_layer(device, &layer, &x[row * n..(row + 1) * n], 1, true).out)
                    .collect();
                for n_rows in [2u32, 3, 4, 8] {
                    let batch = run_layer(device, &layer, &x[..n_rows as usize * n], n_rows, false);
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

/// The kernels a device may choose ([`ExpertKernels::measure`]) on the types that have two:
/// gate and up of IQ2_S, Q4_K and Q5_K in the plain form's second shape and down of Q5_1 and
/// Q8_0 in rows match the reference at the model's widths and give the bits of the first
/// kernels (the hidden values and the sums: which kernel the probe takes changes no reply,
/// #147); and a row has the same bits alone and in a step of 2, 3, 4 or 8 rows, whichever
/// kernels each step takes.
#[test]
fn the_kernels_a_device_chooses_match_the_reference_and_keep_the_bits() {
    let Some(gpus) = gpus() else { return };
    let other =
        ExpertChoice { gate_up_w4: [true; 4], down_rows: [true; 4], ..ExpertChoice::DEFAULT };
    let shaped = ExpertChoice { gate_up_w4: [true; 4], ..ExpertChoice::DEFAULT };
    // A step of one row in the second shape and down in rows, larger ones in the first
    // kernels but down in rows at 4: what a measurement may choose.
    let mixed = ExpertChoice {
        gate_up_w4: [true, false, false, false],
        down_rows: [true, false, true, false],
        ..other
    };
    let pairs = [
        (GgmlType::IQ2_S, GgmlType::Q2_0),
        (GgmlType::Q4_K, GgmlType::Q5_1),
        (GgmlType::Q5_K, GgmlType::Q8_0),
        (GgmlType::IQ2_S, GgmlType::Q5_1),
    ];
    for (i, (gate_ty, down_ty)) in pairs.into_iter().enumerate() {
        let shape = wide_shape(gate_ty, down_ty);
        let name = format!("{gate_ty} and {down_ty}, {} x {}", shape.n_embd, shape.n_ff);
        let layer = layer_of(name, shape, 1100 + i as u64, &mut random_blocks_of_one_size);
        let n = shape.n_embd as usize;
        let mut rng = Rng(0x5851f42d4c957f2d + i as u64);
        let x: Vec<f32> = (0..8 * n).map(|_| rng.activation()).collect();
        for device in gpus {
            for n_rows in [1u32, 2, 4, 8] {
                let x = &x[..n_rows as usize * n];
                let run = run_layer_as(device, &layer, x, n_rows, false, other);
                let dev = check_run(&layer, x, n_rows, &run);
                assert_close(&layer, device, n_rows, &dev);
                let first = run_layer(device, &layer, x, n_rows, false);
                let second = run_layer_as(device, &layer, x, n_rows, false, shaped);
                assert_eq!(first.hidden, second.hidden, "{}: {n_rows} rows", layer.name);
                assert_eq!(first.out, run.out, "{}: {n_rows} rows, down in rows", layer.name);
            }
            for choice in [other, mixed] {
                let alone: Vec<Vec<f32>> = (0..8)
                    .map(|row| {
                        run_layer_as(device, &layer, &x[row * n..(row + 1) * n], 1, true, choice)
                            .out
                    })
                    .collect();
                for n_rows in [2u32, 3, 4, 8] {
                    let x = &x[..n_rows as usize * n];
                    let batch = run_layer_as(device, &layer, x, n_rows, false, choice);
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

/// The measurement at load: it chooses for a shape with two kernels and keeps the choice, a
/// second call and a second set of the device's kernels take it without measuring again, and
/// a shape with one kernel each is not probed.
#[test]
fn the_kernels_of_a_shape_are_measured_once_per_device() {
    let Some(gpus) = gpus() else { return };
    let probed = wide_shape(GgmlType::Q4_K, GgmlType::Q5_1);
    let single = wide_shape(GgmlType::IQ2_XXS, GgmlType::Q2_0);
    for device in gpus {
        let kernels = ExpertKernels::load(device).unwrap();
        let choice = kernels.measure(&probed, &[]).unwrap();
        assert!(choice.measured);
        // The second shape of gate and up is offered (and timed) up to 4 rows.
        for rows in 0..4 {
            assert_eq!(choice.gate_up_us[rows][1] > 0.0, rows < 3, "{choice:?}");
            assert!(choice.gate_up_us[rows][0] > 0.0, "{choice:?}");
        }
        assert_down_timed(&choice);
        assert!(!choice.gate_up_w4[3], "{choice:?}");
        eprintln!("{}: {choice:?}", device.info().name);
        assert_eq!(kernels.choice(&probed), choice);
        assert_eq!(ExpertKernels::load(device).unwrap().measure(&probed, &[]).unwrap(), choice);
        let one = kernels.measure(&single, &[]).unwrap();
        assert!(one.measured);
        assert_eq!(one.gate_up_w4, [false; 4]);
        assert_eq!(one.down_rows, [false; 4]);
        assert_eq!(one.gate_up_us, [[0.0; 2]; 4]);
    }
}

/// The probe's down: the whole layer with each down kernel at every number of rows, the kernel
/// in rows taken where it was faster by the margin.
fn assert_down_timed(choice: &ExpertChoice) {
    for rows in 0..4 {
        let [first, in_rows] = choice.down_us[rows];
        assert!(first > 0.0 && in_rows > 0.0, "{choice:?}");
        assert_eq!(choice.down_rows[rows], in_rows < first * 0.98, "{choice:?}");
    }
}

/// The probe on samples of a model's experts: samples that are not of the shape are refused,
/// samples of the shape are measured.
#[test]
fn the_probe_times_samples_of_the_shape() {
    let Some(gpus) = gpus() else { return };
    let shape = wide_shape(GgmlType::Q5_K, GgmlType::Q8_0);
    let gate = vec![0u8; shape.pair_bytes().unwrap() as usize];
    let down = vec![0u8; shape.down_bytes().unwrap() as usize];
    for device in gpus {
        let kernels = ExpertKernels::load(device).unwrap();
        let short = ExpertSample { gate: &gate[1..], up: &gate, down: &down };
        assert!(kernels.measure(&shape, &[short]).is_err());
        assert!(!kernels.choice(&shape).measured);
        let sample = ExpertSample { gate: &gate, up: &gate, down: &down };
        let choice = kernels.measure(&shape, &[sample; 3]).unwrap();
        assert!(choice.measured, "{choice:?}");
        // The second shape of gate and up is offered (and timed) up to 4 rows.
        for rows in 0..4 {
            assert_eq!(choice.gate_up_us[rows][1] > 0.0, rows < 3, "{choice:?}");
            assert!(choice.gate_up_us[rows][0] > 0.0, "{choice:?}");
        }
        assert_down_timed(&choice);
        assert!(!choice.gate_up_w4[3], "{choice:?}");
        eprintln!("{} on samples: {choice:?}", device.info().name);
    }
}

/// A layer of the model the kernels were written for, at its widths (rows of 2560 for gate and
/// up, 640 for down: the down kernel of Q2_0 then has idle lanes and a partial last segment),
/// with generated blocks.
fn wide_layer(gate_ty: GgmlType, seed: u64) -> Layer<'static> {
    let shape = wide_shape(gate_ty, GgmlType::Q2_0);
    let name = format!("{gate_ty} and Q2_0, {} x {}", shape.n_embd, shape.n_ff);
    layer_of(name, shape, seed, &mut random_blocks_of_one_size)
}

/// Whether the expert kernels of `device` wait for what the host sends while they run. AMD's look
/// once: the host hands everything over before it launches them (`ares_gpu::ExpertHandoff::Split`).
fn waits(device: &Device) -> bool {
    device.info().vendor() == Vendor::Nvidia
}

/// Makes the rig's stream wait for what was enqueued on `other`, as the store does before a step
/// launches the experts it handed over (`Slots::hand_over`).
fn hand_over(rig: &Rig, other: &Stream) {
    let done = Event::new(rig.stream.device()).unwrap();
    done.record(other).unwrap();
    rig.stream.wait_event(&done).unwrap();
}

/// Checks that the rows of `out`, of `n` values each, that the mask `lost` names hold no numbers
/// and the others only numbers.
fn assert_lost(out: &[f32], n: usize, lost: u32, what: &str) {
    for (b, row) in out.chunks(n).enumerate() {
        let lost = lost >> b & 1 == 1;
        assert!(row.iter().all(|v| v.is_nan() == lost), "{what}: row {b}, lost: {lost}");
    }
}

/// Whether `stream` still works a while from now. HIP answers for a marker it enqueues when it is
/// asked (`hipStreamQuery`), so the first answer after a kernel is always "not yet".
fn still_busy(stream: &Stream) -> bool {
    std::thread::sleep(std::time::Duration::from_millis(30));
    stream.is_idle().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(10));
    !stream.is_idle().unwrap()
}

/// Steps of 2 rows on a small layer, and of 4 and 8 rows at the widths of the model: the
/// kernels for up to 2, 4 and 8 rows, the last with 3 rows a lane in the down kernel of Q2_0.
fn waiting_layers(gate_ty: GgmlType, seed: u64) -> [(Layer<'static>, u32); 5] {
    let of = |activation| synthetic_layer_in(gate_ty, GgmlType::Q8_0, activation, seed + 3);
    [
        (of(Activation::SquaredRelu { bound: 16.0 }), 3),
        (of(Activation::SwiGlu { clamp: Some(1.0) }), 1),
        (synthetic_layer(gate_ty, seed), 2),
        (wide_layer(gate_ty, seed + 1), 4),
        (wide_layer(gate_ty, seed + 2), 8),
    ]
}

#[test]
fn a_missing_expert_is_waited_for_on_the_device() {
    let Some(gpus) = gpus() else { return };
    // IQ2_XXS has the whole-row form of gate and up, IQ2_S the plain one.
    for gate_ty in [GgmlType::IQ2_XXS, GgmlType::IQ2_S] {
        for (layer, n_rows) in waiting_layers(gate_ty, 31) {
            for device in gpus {
                check_missing_expert(device, &layer, n_rows, ExpertChoice::DEFAULT);
            }
        }
    }
}

/// A step of `n_rows` rows on `layer` with the last picked expert missing, on the kernels
/// `choice` names: the step waits for it, and when it is uploaded the result is the bits of a
/// step that had it from the start. On AMD's cards the step does not wait: launched without the
/// expert it ends and gives the rows that picked it no numbers, and launched behind the upload it
/// gives those bits.
fn check_missing_expert(device: &Device, layer: &Layer<'_>, n_rows: u32, choice: ExpertChoice) {
    let shape = &layer.shape;
    let n = shape.n_embd as usize;
    let mut rng = Rng(7);
    let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
    let reference = run_layer_as(device, layer, &x, n_rows, true, choice);

    let rig = Rig::new(device, layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
    rig.experts.keep_choice(shape, choice);
    let record = rig.route(shape, &x, n_rows, 1);
    let picked: Vec<u32> = RouteRecord::parse(&record, shape.top_k, n_rows)
        .unwrap()
        .groups()
        .map(|g| g.expert)
        .collect();
    // All but the last picked expert are there.
    let (late, present) = picked.split_last().unwrap();
    for (slot, expert) in present.iter().enumerate() {
        rig.put_expert(shape, slot as u32, &(layer.expert)(*expert));
        rig.set_entry(*expert, slot as i32);
    }
    rig.enqueue_experts(shape, n_rows, None);
    if waits(device) {
        assert!(
            still_busy(&rig.stream),
            "{}, {n_rows} rows: the step must wait for the missing expert",
            layer.name
        );
    } else {
        rig.stream.synchronize().unwrap();
        let (_, out) = rig.read_out(shape, n_rows);
        let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
        let wanted = record.groups().last().unwrap().rows;
        assert_lost(&out, n, wanted, &format!("{}: an expert that is not there", layer.name));
    }

    // The repair, as the store does it: the expert's bytes from pinned
    // memory on another stream, then its table entry.
    let upload = Stream::new(device, 0).unwrap();
    let matrices = (layer.expert)(*late);
    let slot = present.len() as u32;
    let stride = shape.slot_bytes().unwrap();
    let mut staging = PinnedBuffer::new(device, stride as usize + 4).unwrap();
    let offsets = [0, shape.up_offset().unwrap(), shape.down_offset().unwrap()];
    // SAFETY: the pinned buffer holds `stride + 4` bytes and lives until
    // the stream has been synchronized below; the ranges are inside it
    // and inside the pool's slot.
    unsafe {
        let base = staging.as_mut_ptr();
        for (matrix, offset) in matrices.iter().zip(offsets) {
            std::ptr::copy_nonoverlapping(matrix.as_ptr(), base.add(offset as usize), matrix.len());
            upload
                .copy_from_host(
                    rig.pool.ptr().offset(u64::from(slot) * stride + offset),
                    base.add(offset as usize),
                    matrix.len(),
                )
                .unwrap();
        }
        let entry = base.add(stride as usize);
        std::ptr::copy_nonoverlapping((slot as i32).to_le_bytes().as_ptr(), entry, 4);
        upload.copy_from_host(rig.table.ptr().offset(4 * u64::from(*late)), entry, 4).unwrap();
    }
    if !waits(device) {
        hand_over(&rig, &upload);
        rig.enqueue_experts(shape, n_rows, None);
    }
    rig.stream.synchronize().unwrap();
    upload.synchronize().unwrap();
    let (_, out) = rig.read_out(shape, n_rows);
    assert_eq!(out, reference.out, "{}, {n_rows} rows: waiting changed the result", layer.name);
}

/// Experts that lie in page-locked RAM mapped for the device, read there by the decode kernels
/// (#219): half of the picks have no slot and are published in the layer's table of experts in
/// RAM, each matrix at an offset of its own (as a read from the file leaves them in a RAM slot),
/// and the last of them only while the step waits for it (on AMD's cards the step's launch waits
/// for that copy, as the server has it). The result is the bits of a step that had every expert
/// in a slot.
#[test]
fn experts_in_ram_are_read_where_they_lie() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_XXS, GgmlType::IQ2_S, GgmlType::Q4_K] {
        for (layer, n_rows) in waiting_layers(gate_ty, 41) {
            for device in gpus {
                check_experts_in_ram(device, &layer, n_rows);
            }
        }
    }
}

fn check_experts_in_ram(device: &Device, layer: &Layer<'_>, n_rows: u32) {
    let shape = &layer.shape;
    let n = shape.n_embd as usize;
    let mut rng = Rng(11);
    let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
    let reference = run_layer(device, layer, &x, n_rows, true);

    let mut rig = Rig::new(device, layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
    let far = DeviceBuffer::new(device, FarExpert::BYTES * u64::from(shape.n_experts)).unwrap();
    far.write(0, &vec![0u8; (FarExpert::BYTES * u64::from(shape.n_experts)) as usize]).unwrap();
    rig.far = Some(far);
    let record = rig.route(shape, &x, n_rows, 1);
    let picked: Vec<u32> = RouteRecord::parse(&record, shape.top_k, n_rows)
        .unwrap()
        .groups()
        .map(|g| g.expert)
        .collect();
    type Picks = Vec<(usize, u32)>;
    let (in_ram, in_vram): (Picks, Picks) =
        picked.iter().copied().enumerate().partition(|(i, _)| i % 2 == 0);
    for (slot, (_, expert)) in in_vram.iter().enumerate() {
        rig.put_expert(shape, slot as u32, &(layer.expert)(*expert));
        rig.set_entry(*expert, slot as i32);
    }
    // Each expert's matrices in mapped host memory, 48 bytes behind a 4096-byte boundary and
    // each matrix on a boundary of its own, as reads leave them in a RAM slot.
    let matrices: Vec<[Vec<u8>; 3]> = in_ram.iter().map(|(_, e)| (layer.expert)(*e)).collect();
    let part =
        matrices.iter().flat_map(|m| m.iter().map(Vec::len)).max().unwrap().next_multiple_of(4096)
            + 4096;
    let (mut ram, at) = PinnedBuffer::mapped(device, 3 * part * in_ram.len() + 64).unwrap();
    let mut records = Vec::new();
    for (i, m) in matrices.iter().enumerate() {
        let mut addresses = [0u64; 3];
        for (j, matrix) in m.iter().enumerate() {
            let offset = (3 * i + j) * part + 48;
            // SAFETY: inside the buffer: each part holds a matrix and its offset.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    matrix.as_ptr(),
                    ram.as_mut_ptr().add(offset),
                    matrix.len(),
                );
            }
            addresses[j] = at.offset(offset as u64).as_raw();
        }
        let [gate, up, down] = addresses;
        records.push(FarExpert { gate, up, down });
    }
    // Every record but the last is published before the step.
    let far = rig.far.as_ref().unwrap();
    let (late, early) = in_ram.split_last().unwrap();
    for ((_, expert), record) in early.iter().zip(&records) {
        far.write(FarExpert::BYTES * u64::from(*expert), &record.to_bytes()).unwrap();
    }
    if waits(device) {
        rig.enqueue_experts(shape, n_rows, None);
        assert!(
            still_busy(&rig.stream),
            "{}, {n_rows} rows: the step must wait for the unpublished expert",
            layer.name
        );
    }
    // Published as the store does it: up and down, then gate, on a stream of their own.
    let publish = Stream::new(device, 0).unwrap();
    let mut words = PinnedBuffer::new(device, 32).unwrap();
    let bytes = records.last().unwrap().to_bytes();
    let base = far.ptr().offset(FarExpert::BYTES * u64::from(late.1));
    // SAFETY: the pinned words live until the stream is synchronized below; both ranges are
    // inside the record.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr(), 32);
        let rest = FarExpert::REST_OFFSET;
        publish.copy_from_host(base.offset(rest), words.as_ptr().add(rest as usize), 16).unwrap();
        publish.copy_from_host(base, words.as_ptr(), 8).unwrap();
    }
    if !waits(device) {
        hand_over(&rig, &publish);
        rig.enqueue_experts(shape, n_rows, None);
    }
    rig.stream.synchronize().unwrap();
    publish.synchronize().unwrap();
    let (_, out) = rig.read_out(shape, n_rows);
    assert_eq!(
        out, reference.out,
        "{}, {n_rows} rows: experts read in RAM changed the result",
        layer.name
    );
}

/// The load's price of an expert served over the link. In a step split at its experts they are
/// launched behind the upload, so it costs no less than the upload alone. The first AMD card was
/// priced at 5 us against an upload of 79 (#514): its kernels, launched before the upload, did not
/// wait for it. Kernels that wait may do the rest of the layer meanwhile.
#[test]
fn an_expert_served_in_a_split_step_costs_no_less_than_its_upload() {
    let Some(gpus) = gpus() else { return };
    let shape = ExpertShape {
        n_embd: 2048,
        n_ff: 768,
        n_experts: 64,
        top_k: 8,
        gate_ty: GgmlType::Q4_K,
        down_ty: GgmlType::Q4_K,
        form: ExpertForm::PLAIN,
    };
    for device in gpus {
        let kernels = ExpertKernels::load(device).unwrap();
        for split in [true, false] {
            if !split && !waits(device) {
                continue;
            }
            let price = kernels.price_in_ram(&shape, split).unwrap();
            eprintln!("{}, split {split}: {price:?}", device.info().name);
            assert!(price.upload > 0.0 && price.served > 0.0, "{price:?}");
            assert!(!split || price.served >= price.upload, "{price:?}");
        }
    }
}

/// The host computes an expert instead of uploading it: the kernels leave
/// the claimed group out, wait for the host's sums and add them. On AMD's cards the claim and
/// the sums are there before the kernels are launched.
#[test]
fn a_claimed_expert_comes_from_the_host() {
    let Some(gpus) = gpus() else { return };
    for gate_ty in [GgmlType::IQ2_S, GgmlType::IQ2_XXS] {
        for (layer, n_rows) in waiting_layers(gate_ty, 47) {
            for device in gpus {
                check_claimed_expert(device, &layer, n_rows, ExpertChoice::DEFAULT);
            }
        }
    }
}

/// A step of `n_rows` rows on `layer` whose last group the host claims, on the kernels
/// `choice` names.
fn check_claimed_expert(device: &Device, layer: &Layer<'_>, n_rows: u32, choice: ExpertChoice) {
    let shape = &layer.shape;
    let n = shape.n_embd as usize;
    let rows = n_rows as usize;
    let mut rng = Rng(11);
    let x: Vec<f32> = (0..rows * n).map(|_| rng.activation()).collect();
    let reference = run_layer_as(device, layer, &x, n_rows, true, choice);

    // The router's part of a step with the experts in `resident` in slots: the rig, the other
    // groups, which the host is to claim, and the rows that picked one of them.
    let start = |token: u32, resident: &dyn Fn(usize, usize) -> bool| {
        let rig = Rig::with_host(device, layer, n_rows, u64::from(shape.top_k * n_rows) + 2);
        rig.experts.keep_choice(shape, choice);
        let record = rig.route(shape, &x, n_rows, token);
        let record = RouteRecord::parse(&record, shape.top_k, n_rows).unwrap();
        let picked: Vec<(u32, u32)> = record.groups().map(|g| (g.expert, g.rows)).collect();
        let (mut claimed, mut wanted) = (Vec::new(), 0u32);
        for (group, (expert, rows)) in picked.iter().enumerate() {
            if resident(group, picked.len()) {
                rig.put_expert(shape, group as u32, &(layer.expert)(*expert));
                rig.set_entry(*expert, group as i32);
            } else {
                claimed.push(group as u32);
                wanted |= *rows;
            }
        }
        (rig, claimed, wanted)
    };
    // Such a step with the others claimed, the host delivering `sums`. Returns the output and
    // whether the step waited for the host.
    let run = |token: u32, resident: &dyn Fn(usize, usize) -> bool, sums: &[f32]| {
        let (rig, claimed, _) = start(token, resident);
        if !waits(device) {
            rig.claim(token, &claimed, 0);
            rig.deliver(token, sums);
            hand_over(&rig, &rig.reply.as_ref().unwrap().0);
            rig.enqueue_experts(shape, n_rows, None);
            rig.stream.synchronize().unwrap();
            let missed = !claimed.is_empty();
            return (rig.read_out(shape, n_rows).1, missed, missed);
        }
        rig.enqueue_experts(shape, n_rows, None);
        let waited_for_claim = still_busy(&rig.stream);
        // A claim of an earlier record must not count.
        rig.claim(token.wrapping_sub(1), &claimed, 0);
        assert_eq!(waited_for_claim, still_busy(&rig.stream));
        rig.claim(token, &claimed, 1);
        let waited_for_sums = still_busy(&rig.stream);
        rig.deliver(token, sums);
        rig.stream.synchronize().unwrap();
        let (_, out) = rig.read_out(shape, n_rows);
        (out, waited_for_claim, waited_for_sums)
    };

    let zeros = vec![0.0f32; rows * n];
    let sums: Vec<f32> = (0..rows * n).map(|_| rng.activation()).collect();
    let last = |group: usize, groups: usize| group + 1 < groups;
    // Everything in slots: the share is never read, nothing waits.
    let (all, waited, waited_for_sums) = run(5, &|_, _| true, &sums);
    assert!(
        !waited && !waited_for_sums,
        "{}: a layer without a miss must not wait for the host",
        layer.name
    );
    assert_eq!(
        all, reference.out,
        "{}: a host share must not change a layer without a miss",
        layer.name
    );
    // The last group claimed: the step waits for the claim, then for
    // the sums, and adds exactly them.
    let (without, waited, waited_for_sums) = run(6, &last, &zeros);
    assert!(
        waited && waited_for_sums,
        "{}: the step must wait for the claim and for the sums",
        layer.name
    );
    let (with, _, _) = run(7, &last, &sums);
    let expected: Vec<f32> = without.iter().zip(&sums).map(|(o, s)| o + s).collect();
    assert_eq!(with, expected, "{}: the host's sums are added to the rows as they are", layer.name);
    // The claimed group alone, by the device: both halves together are
    // the whole layer, to the rounding of a different order of additions.
    let (only, _, _) = run(8, &|group, groups| group + 1 == groups, &zeros);
    let norm = reference.out.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
    let err = (reference.out.iter().zip(without.iter().zip(&only)))
        .map(|(r, (a, b))| (f64::from(*r) - f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>();
    assert!(
        (err / norm).sqrt() < 1e-6,
        "{}: the claimed and the computed part do not add up",
        layer.name
    );
    assert!(only.iter().any(|v| *v != 0.0), "the claimed expert contributes something");
    if waits(device) {
        return;
    }
    // Kernels that look once take neither a claim nor sums of an earlier record: without the
    // claim the rows that picked the expert get no numbers, without the sums no row does.
    for (claim, sums_of, what) in [(9, 10, "an old claim"), (10, 9, "old sums")] {
        let (rig, claimed, wanted) = start(10, &last);
        rig.claim(claim, &claimed, 0);
        rig.deliver(sums_of, &sums);
        hand_over(&rig, &rig.reply.as_ref().unwrap().0);
        rig.enqueue_experts(shape, n_rows, None);
        rig.stream.synchronize().unwrap();
        let lost = if claim == 10 { u32::MAX } else { wanted };
        let (_, out) = rig.read_out(shape, n_rows);
        assert_lost(&out, n, lost, &format!("{}, {n_rows} rows, {what}", layer.name));
    }
}

/// The kernels a device may choose instead of the first ones (the second shape of gate and up,
/// down in rows) wait for a missing expert and take a claimed one's sums from the host as the
/// first ones do: steps of 2 rows on a small layer, of 4 and 8 at the model's widths, with the
/// down types of the UD files.
#[test]
fn the_kernels_a_device_chooses_wait_for_missing_and_claimed_experts() {
    let Some(gpus) = gpus() else { return };
    let other =
        ExpertChoice { gate_up_w4: [true; 4], down_rows: [true; 4], ..ExpertChoice::DEFAULT };
    let pairs = [
        (GgmlType::IQ2_S, GgmlType::Q5_1),
        (GgmlType::Q4_K, GgmlType::Q5_1),
        (GgmlType::Q5_K, GgmlType::Q8_0),
    ];
    for (i, (gate_ty, down_ty)) in pairs.into_iter().enumerate() {
        let seed = 61 + 4 * i as u64;
        let wide = |seed| {
            let shape = wide_shape(gate_ty, down_ty);
            let name = format!("{gate_ty} and {down_ty}, {} x {}", shape.n_embd, shape.n_ff);
            layer_of(name, shape, seed, &mut random_blocks_of_one_size)
        };
        let layers = [
            (synthetic_layer_of(gate_ty, down_ty, seed), 2),
            (wide(seed + 1), 4),
            (wide(seed + 2), 8),
        ];
        for (layer, n_rows) in &layers {
            for device in gpus {
                check_missing_expert(device, layer, *n_rows, other);
                check_claimed_expert(device, layer, *n_rows, other);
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
    let mut layers: BTreeMap<String, usize> = BTreeMap::new();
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
        assert_eq!(gate.ty, up.ty);
        if shape.check().is_err() {
            eprintln!("blk.{index}: no expert kernel for {} / {}", gate.ty, down.ty);
            continue;
        }
        let (gate_bytes, down_bytes) =
            (shape.pair_bytes().unwrap() as usize, shape.down_bytes().unwrap() as usize);
        let gguf = &gguf;
        let layer = Layer {
            name: format!("blk.{index} ({} / {})", gate.ty, down.ty),
            shape,
            router: bytes_f32(gguf.data(tensor("ffn_gate_inp"))),
            bias: None,
            expert: Box::new(move |e| {
                let e = e as usize;
                [
                    gguf.data(gate)[e * gate_bytes..(e + 1) * gate_bytes].to_vec(),
                    gguf.data(up)[e * gate_bytes..(e + 1) * gate_bytes].to_vec(),
                    gguf.data(down)[e * down_bytes..(e + 1) * down_bytes].to_vec(),
                ]
            }),
        };
        for n_rows in [1u32, 4, 8] {
            let n = shape.n_embd as usize;
            let x: Vec<f32> = (0..n_rows as usize * n).map(|_| rng.activation()).collect();
            for device in gpus {
                let run = run_layer(device, &layer, &x, n_rows, n_rows != 4);
                let dev = check_run(&layer, &x, n_rows, &run);
                assert_close(&layer, device, n_rows, &dev);
            }
        }
    }
}
