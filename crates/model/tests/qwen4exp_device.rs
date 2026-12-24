//! `qwen4exp` on devices against the CPU reference, on a made-up model with
//! every part of the architecture at sizes the kernels take.
//!
//! The tests open GPUs and are skipped unless `ARES_TEST_CUDA=1` is set.
//! `ARES_TEST_DEVICES` names the devices by the driver's index (`0`, or `0,1`
//! for two; default `0`). Two devices get the layers split between them;
//! with `ARES_TEST_SPREAD=tensor` both work on every layer instead
//! (`ARES_TEST_MIXER` names which of the two holds the streams, default the
//! first; `ARES_TEST_SHARED=mixer` puts the shared expert there). The model
//! then has 96 experts per layer instead of 48, so that each device owns as
//! many as one device holds of a layer in the other tests; `ARES_TEST_EXPERTS`
//! sets the number for any run.
//!
//! What is exact and what is not: the made-up model stores its dense matrices
//! as f32, f16 and bf16, which the weight kernels multiply with unquantized
//! activations, so every dense product is exact to f32 rounding. Two things
//! are not, and they are the engine's own: the routed experts, whose kernels
//! round the activations to 8 bits twice (their types are those of the real
//! file), and K and V in `q8`. The numbers the tests print say how much each
//! costs; the bounds they assert are those numbers with room.

use std::path::PathBuf;
use std::sync::Arc;

use ares_core::GgmlType;
use ares_cuda::{
    CacheFormat, Device, ExpertChoice, ExpertKernels, ExpertShape, KeyFormat, Precision, Prune,
    PruneRule, PruneWeights, Route,
};
use ares_gguf::Gguf;
use ares_gpu::GpuDevice;
use ares_model::qwen4exp::device::{
    InRam, IndexerOut, LayerOut, MixtureGpu, ModelOptions, Options, PHASES, Phase, Probe, Profile,
    PruneSetup, RoleMemory, Rows, Session, SessionOptions, Spread, Wanted, near_price,
};
use ares_model::qwen4exp::reference::pieces;
use ares_model::qwen4exp::synthetic::{NgramShape, Shape, Synthetic, Types};
use ares_model::qwen4exp::{Config, LogitRows, Recorder, Reference, SequenceState, Weights};
use ares_runtime::expert_store::{ExpertNeighbours, Near, ProfileKey, Serve, StoreStats};
use common::gpu::devices;
use common::helpers::{is_near_best, selection_near_ties};

mod common;

/// The spread the tests of two devices ask for: both on every layer when
/// `ARES_TEST_SPREAD=tensor`. `ARES_TEST_CORE_SHARE` is the mixer's share of
/// the recurrent heads (0.5 unless given): with 1 and `ARES_TEST_SHARED=mixer`
/// the worker holds experts and nothing else.
fn tensor() -> Option<Spread> {
    let var = |name: &str| std::env::var(name).ok();
    (var("ARES_TEST_SPREAD").as_deref() == Some("tensor")
        && var("ARES_TEST_DEVICES").is_some_and(|d| d.contains(',')))
    .then(|| Spread::Tensor {
        mixer: Some(var("ARES_TEST_MIXER").and_then(|m| m.parse().ok()).unwrap_or(0)),
        core_share: Some(var("ARES_TEST_CORE_SHARE").and_then(|m| m.parse().ok()).unwrap_or(0.5)),
        shared_on_mixer: Some(var("ARES_TEST_SHARED").as_deref() == Some("mixer")),
        worker_shares: None,
    })
}

/// The layers whose experts one device has slots for: all of them when both
/// devices work on every layer.
fn layers_per_device(n_layer: usize, devices: usize) -> usize {
    if tensor().is_some() { n_layer } else { n_layer / devices }
}

/// Three streams of 256, attention heads and indexer keys of 128, a selection
/// budget of two blocks (rows select from their twelfth cell on), 48 experts
/// of which a row uses 3, an n-gram table of IQ4_NL rows of 32 values.
fn model(seed: u64) -> Synthetic {
    let shape = Shape {
        n_embd: 256,
        mixer_rank: 32,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        rope_dim: 64,
        rope_sections: [11, 11, 10, 0],
        indexer_heads: 3,
        indexer_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
        state_size: 128,
        // Twice the experts when two devices share them: each then owns as
        // many per layer as one device holds of a layer otherwise.
        // (`ARES_TEST_EXPERTS` gives a split by layers the same model, to
        // compare the two.)
        n_expert: std::env::var("ARES_TEST_EXPERTS")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(if tensor().is_some() { 96 } else { 48 }),
        n_expert_used: 3,
        expert_ff: 64,
        shared_ff: 64,
        ngram: Some(NgramShape {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 4,
            conv_kernel: 4,
            eos_token: 7,
            image_token: 9,
            head_vocab: vec![101, 103, 107, 109, 113, 127, 131, 137],
            spare_rows: 4,
        }),
        ..Shape::small()
    };
    Synthetic { shape, seed, types: Types::Shipped, lazy_type: Some(GgmlType::IQ4_NL) }
}

/// [`model`] with experts whose down matrices `down_ty` can hold: an inner width of 64, or
/// of the type's block where that is larger.
fn model_of(seed: u64, down_ty: GgmlType) -> Synthetic {
    let mut synthetic = model(seed);
    synthetic.shape.expert_ff = (down_ty.block_values() as usize).max(64);
    synthetic
}

/// Every weight type once as the type of gate and up and once as the type of down: the
/// pair `i` has gate and up of type `i` and down of the type seven places on, so that the
/// pairs mix the families (k-quants with i-quants, floats with quantized types).
fn type_pairs() -> Vec<(GgmlType, GgmlType)> {
    let types: Vec<GgmlType> = ExpertShape::types().collect();
    (0..types.len()).map(|i| (types[i], types[(i + 7) % types.len()])).collect()
}

fn open(name: &str, bytes: &[u8]) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4dev-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn options(devices: usize, n_layer: usize, kv: CacheFormat) -> SessionOptions {
    let model = ModelOptions {
        part: Options {
            kv: (kv, kv),
            logit_rows: 8,
            window_rows: 8,
            cells: 512,
            ..Options::default()
        },
        // The tests share the cards with whatever else runs.
        headroom: 512 << 20,
        spread: tensor().unwrap_or(Spread::Layers),
        bounds: (devices == 2 && tensor().is_none()).then(|| vec![0, n_layer / 2, n_layer]),
        // Every expert has a slot: none is to be evicted between steps.
        reserve: Some(0),
        cpu_workers: Some(2),
        ..ModelOptions::default()
    };
    SessionOptions { model, ram_tier: Some(64 << 20), ..SessionOptions::default() }
}

fn session<'g, D: GpuDevice>(
    gguf: &'g Gguf,
    c: &Config,
    w: &'g Weights<'g>,
    devices: Vec<D>,
    kv: CacheFormat,
) -> Session<'g, D::Gpu>
where
    D::Gpu: MixtureGpu,
{
    let opts = options(devices.len(), c.n_layer, kv);
    let mut session = Session::open(gguf, c, w, devices, opts).expect("the model opens");
    let n_expert = c.experts().count as u32;
    let fill = session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
    // Whether the room or the fill was short.
    let slots: usize = {
        let store = session.store();
        (0..store.n_layers()).map(|layer| store.slots(layer).0).sum()
    };
    assert_eq!(
        fill.uploads as usize,
        c.n_layer * c.experts().count,
        "every expert has a slot: {slots} slots in VRAM, {fill:?}"
    );
    session
}

/// The relative RMS difference of `got` from `want`.
fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut diff, mut size) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += (f64::from(*g) - f64::from(*w)).powi(2);
        size += f64::from(*w).powi(2);
    }
    (diff / size.max(1e-30)).sqrt()
}

fn arg_max(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as u32
}

/// What a layer of the reference reads and gives, for the rows of one step.
struct Expected {
    input: Vec<f32>,
    output: Vec<f32>,
    core: Vec<f32>,
    ffn: Vec<f32>,
    picks: Vec<Vec<u32>>,
    /// Per row of an attention layer, the cells it read and the scores of its blocks.
    selections: Vec<Option<(Vec<u32>, Vec<f32>)>>,
}

/// Whether the reference's choice of the blocks a row reads was a near tie: two blocks next to
/// each other in the order of their scores, where the cells the row reads change between them
/// (the last block taken and the first left, and the last two taken when the last gives only
/// part of its cells), score within a thousandth of each other. The device scores the blocks
/// from f16 keys and may take the other one; the row then reads other cells, and its attention
/// output differs from the reference's by tenths (0.45 and 0.59 in two rows of 342 with both
/// devices on every layer, 2026-11-27, at scores 20.2737 against 20.2728 and 28.2704 against
/// 28.2694). That is the model's near tie, not the engine's error.
fn selection_is_a_near_tie(block: usize, cells: &[u32], scores: &[f32]) -> bool {
    !selection_near_ties(block, cells, scores, 1e-3).is_empty()
}

/// Feeds every layer the reference's input and keeps the worst difference of
/// what it gives, by kind of layer. A row of an attention layer that read other blocks than the
/// reference at a near tie (its choice was one, [`selection_is_a_near_tie`], and its attention
/// output differs by more than [`FLIPPED`]) is counted, and left out of the core's difference.
struct Compare<'a> {
    expected: &'a [Expected],
    attention: &'a [bool],
    /// Cells per block of the indexer.
    block: usize,
    /// Recurrent and attention layers: core output, expert output, residual.
    worst: [[f64; 3]; 2],
    rows: usize,
    same_picks: usize,
    /// Rows of attention layers, and those that read other blocks at a near tie.
    attention_rows: usize,
    flipped: usize,
}

/// The difference of a row's attention output from the reference's (relative RMS) above which
/// the row read other cells: rows that read the same differ by rounding (up to 1.3e-2 with
/// both devices on every layer), rows that read another block by tenths.
const FLIPPED: f64 = 0.1;

impl<'a> Compare<'a> {
    fn new(expected: &'a [Expected], c: &'a Config, worst: [[f64; 3]; 2]) -> Self {
        Self {
            expected,
            attention: &c.attention_layers,
            block: c.indexer.block,
            worst,
            rows: 0,
            same_picks: 0,
            attention_rows: 0,
            flipped: 0,
        }
    }

    /// The relative RMS difference of the attention output of the rows that did not read other
    /// blocks at a near tie.
    fn core_without_flips(&mut self, got: &[f32], want: &Expected) -> f64 {
        let n = got.len() / want.selections.len().max(1);
        let (mut kept_got, mut kept_want) = (Vec::new(), Vec::new());
        for (row, selection) in want.selections.iter().enumerate() {
            self.attention_rows += 1;
            let (ours, theirs) = (&got[row * n..(row + 1) * n], &want.core[row * n..(row + 1) * n]);
            if let Some((cells, scores)) = selection
                && rel_rms(ours, theirs) > FLIPPED
                && selection_is_a_near_tie(self.block, cells, scores)
            {
                self.flipped += 1;
                continue;
            }
            kept_got.extend_from_slice(ours);
            kept_want.extend_from_slice(theirs);
        }
        if kept_want.is_empty() { 0.0 } else { rel_rms(&kept_got, &kept_want) }
    }
}

impl Probe for Compare<'_> {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        Some(self.expected[layer].input.clone())
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        let want = &self.expected[layer];
        let kind = usize::from(self.attention[layer]);
        let core = match self.attention[layer] {
            true => self.core_without_flips(out.core, want),
            false => rel_rms(out.core, &want.core),
        };
        let errors = [core, rel_rms(out.ffn, &want.ffn), rel_rms(out.residual, &want.output)];
        for (worst, error) in self.worst[kind].iter_mut().zip(errors) {
            // A maximum drops what is not a number.
            assert!(error.is_finite(), "layer {layer}: an output that is not a number");
            *worst = worst.max(error);
        }
        for (got, want) in out.picks.iter().zip(&want.picks) {
            self.rows += 1;
            self.same_picks += usize::from(got == want);
        }
    }
}

/// Every layer of the reference for `tokens` after `state`, each fed with the
/// output of the one before.
fn expected(
    reference: &Reference<'_, '_>,
    c: &Config,
    w: &Weights<'_>,
    state: &SequenceState,
    tokens: &[u32],
) -> Vec<Expected> {
    let (n, wide) = (c.n_embd, c.wide());
    let mut r = vec![0.0f32; tokens.len() * wide];
    for (row, &token) in tokens.iter().enumerate() {
        for stream in r[row * wide..(row + 1) * wide].chunks_exact_mut(n) {
            w.token_embd.decode_row(token as usize, stream);
        }
    }
    (0..c.n_layer)
        .map(|layer| {
            let mut rec = Recorder::default();
            let output = reference.block_observed(layer, state, tokens, &r, &mut rec);
            Expected {
                input: std::mem::replace(&mut r, output.clone()),
                output,
                core: rec.tensor_of(Some(layer), "attn_out").unwrap().to_vec(),
                ffn: rec.tensor_of(Some(layer), "ffn_out").unwrap().to_vec(),
                picks: (0..tokens.len()).map(|row| rec.routing[&(layer, row)].0.clone()).collect(),
                selections: match c.attention_layers[layer] {
                    true => (0..tokens.len())
                        .map(|row| rec.selection.get(&(layer, row)).cloned())
                        .collect(),
                    false => Vec::new(),
                },
            }
        })
        .collect()
}

#[test]
fn every_layer_matches_the_reference() {
    let Some(devices) = devices() else { return };
    let route = Route::between(&devices).unwrap();
    every_layer_matches(devices, Some(route));
}

/// [`every_layer_matches_the_reference`] on one Vulkan device (`ARES_TEST_VULKAN`): steps of up
/// to eight rows through the decode kernels, every expert in a slot.
#[test]
fn every_layer_matches_the_reference_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    every_layer_matches(vec![device.clone()], None);
}

/// [`every_layer_matches_the_reference`] on two or more Vulkan devices (`ARES_TEST_VULKAN`,
/// `ARES_TEST_DEVICES` naming them), split by layers. Until chunk F2 the RTX 4070 before the
/// RTX 3060 differed in the second device's layers: the mesh's probe of an import of the other
/// card's memory wrote through an import that the driver backed with memory the importer
/// already held, here 256 bytes of the dense weights of the second part (`ares_vulkan`'s
/// `Shared::exported` now reads through it).
#[test]
fn every_layer_matches_the_reference_on_vulkan_devices_split_by_layers() {
    let Some(devices) = common::gpu::vulkan_list().filter(|d| d.len() >= 2) else { return };
    if let Some(refusing) = devices.iter().find(|d| !d.imports_host_pages()) {
        eprintln!(
            "skipped: {} takes no host pages, so the RAM tier over several devices is refused \
             (the next test)",
            refusing.info().name
        );
        return;
    }
    every_layer_matches(devices, None);
}

/// #438: one tier of experts in RAM serves every device of a model, and a device that takes no
/// host pages (AMD's drivers; any device with `ARES_TEST_VULKAN_HOST_PAGES=allocated`) reads only
/// memory its own driver allocated, so a model over several devices where one takes no host pages
/// is refused by name, at the open.
#[test]
fn a_ram_tier_over_several_vulkan_devices_is_refused_where_one_takes_no_host_pages() {
    let Some(devices) = common::gpu::vulkan_list().filter(|d| d.len() >= 2) else { return };
    if devices.iter().all(|d| d.imports_host_pages()) {
        eprintln!("skipped: every device takes host pages (ARES_TEST_VULKAN_HOST_PAGES=allocated)");
        return;
    }
    let synthetic = model(11);
    let gguf = open("refused", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    let error = match Session::open(&gguf, &c, &w, devices, opts) {
        Ok(_) => panic!("the model opened over devices that cannot share a RAM tier"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("#438") && error.contains("takes no host pages"),
        "the refusal names its reason: {error}"
    );
}

/// The load's price of K and V in RAM (`near_price`, the input of how many pages stay in VRAM)
/// is measured on either backend. Its host copy is found as a far pool's slots are: on Vulkan
/// through a table of the pool's pieces, here one, which the measurement first left empty, so
/// that the kernels read at address 0 and the device never answered.
#[test]
fn the_price_of_k_and_v_in_ram_is_measured_on_cuda_and_on_vulkan() {
    let synthetic = model(11);
    let gguf = open("near", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    if let Some(devices) = devices() {
        near_price_on(&devices[0], &c, "CUDA");
    }
    if let Some(device) = common::gpu::vulkan() {
        near_price_on(device, &c, "Vulkan");
    }
}

/// Measures the price of K and V in RAM on `device` for `config` and checks what it gave.
fn near_price_on<D: GpuDevice>(device: &D, config: &Config, backend: &str)
where
    D::Gpu: MixtureGpu<Device = D>,
{
    for kv in [CacheFormat::Q8, CacheFormat::Q6] {
        let price = near_price::<D::Gpu>(device, config, (kv, kv), 1 << 20).unwrap();
        eprintln!(
            "{backend}, K and V {kv:?}: a cell from RAM {:.2} ns more over {} cells, an upload of \
             1 MiB {:.1} us, measured in {} ms",
            price.far_cell * 1e9,
            price.cells,
            price.upload * 1e6,
            price.took.as_millis()
        );
        assert!(price.cells > 0 && price.layer_bytes > 0, "{backend} {kv:?}: {price:?}");
        assert!(price.far_cell.is_finite() && price.far_cell >= 0.0, "{backend}: {price:?}");
        assert!(price.upload > 0.0 && price.upload < 1.0, "{backend} {kv:?}: {price:?}");
    }
}

/// [`every_layer_matches_the_reference`] on `devices`, which on CUDA reach each other by `route`.
fn every_layer_matches<D: GpuDevice + Clone>(devices: Vec<D>, route: Option<Route>)
where
    D::Gpu: MixtureGpu,
{
    let synthetic = model(11);
    let gguf = open("layers", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    // Steps of every size up to eight rows, 56 cells: past the dense limit
    // of 11 cells from the second step on.
    let steps = [8usize, 5, 1, 6, 8, 3, 2, 7, 8, 4, 4];
    let all = synthetic.shape.tokens(steps.iter().sum(), 3);
    // With `q5` and `q4` the 56 cells are all in exact entries (the first tile
    // and the newest cells stay f16): the exact pool, its table and the exact
    // lists of the rows past the dense limit.
    for kv in [CacheFormat::F16, CacheFormat::Q8, CacheFormat::Q5, CacheFormat::Q4] {
        let mut session = session(&gguf, &c, &w, devices.clone(), kv);
        if let Some(tensor) = &session.placement().tensor {
            // Into each other's memory with peer access, through host memory without.
            assert_eq!(Some(tensor.route), route);
            eprintln!("  both devices on every layer, by the route {:?}", tensor.route);
        }
        let mut state = SequenceState::new(&c);
        let mut worst = [[0.0f64; 3]; 2];
        let (mut rows, mut same_picks, mut attention_rows, mut flipped) = (0, 0, 0, 0);
        let mut at = 0;
        for &count in &steps {
            let tokens = &all[at..at + count];
            let layers = expected(&reference, &c, &w, &state, tokens);
            let mut probe = Compare::new(&layers, &c, worst);
            session
                .step_probed(
                    &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                    &mut probe,
                )
                .unwrap();
            worst = probe.worst;
            rows += probe.rows;
            same_picks += probe.same_picks;
            attention_rows += probe.attention_rows;
            flipped += probe.flipped;
            let window = reference.window(&state, tokens, LogitRows::None).unwrap();
            reference.commit(&mut state, &window, count).unwrap();
            at += count;
        }
        eprintln!(
            "  K/V {kv:?}, {} device(s): recurrent layers: core {:.2e}, experts {:.2e}, residual {:.2e}; \
             attention layers: core {:.2e}, experts {:.2e}, residual {:.2e}; \
             {same_picks} of {rows} rows of layers with the reference's experts; {flipped} of \
             {attention_rows} rows of attention layers read other blocks at a near tie",
            devices.len(),
            worst[0][0],
            worst[0][1],
            worst[0][2],
            worst[1][0],
            worst[1][1],
            worst[1][2],
        );
        // Dense products are exact; the recurrent part differs by rounding.
        assert!(worst[0][0] < 2e-3, "recurrent core {:.2e}", worst[0][0]);
        // Attention reads K and V as stored (f16 or q8; the exact cells of the
        // tile formats are f16) on f16 tensor cores.
        let bound = if kv == CacheFormat::Q8 { 3e-2 } else { 1e-2 };
        assert!(worst[1][0] < bound, "attention core {:.2e}", worst[1][0]);
        // The routed experts round their activations to 8 bits twice.
        for kind in &worst {
            assert!(kind[1] < 8e-2, "experts {:.2e}", kind[1]);
            assert!(kind[2] < 4e-2, "residual {:.2e}", kind[2]);
        }
        assert!(same_picks * 100 >= rows * 97, "{same_picks} of {rows} routings");
        assert!(flipped * 100 <= attention_rows, "{flipped} of {attention_rows} rows flipped");
    }
}

/// Every layer of steps of 9 to 256 rows, each fed the reference's input, against the
/// reference: with the dense matrices as f32 (the float tile kernels: f16 operands, f32
/// sums) and quantized (the tile kernels' integer products), with half of the experts
/// without a slot.
///
/// Measured 2026-11-12 on the RTX 4070, before the float matrices of a wide step took the
/// tile kernels (they were multiplied exactly, eight rows at a time) and after. Float dense
/// matrices: recurrent core 3.6e-7 and 7.4e-4, experts 1.62e-2 and 1.65e-2, attention core
/// 7.9e-3 and 7.7e-3, 2814 and 2804 of 2816 rows with the reference's experts. Quantized:
/// recurrent core 1.57e-2 and 1.59e-2, experts 0.216 and 0.216, attention core 1.65e-2 and
/// 1.84e-2, 2734 and 2746 rows. With f16 sums instead of f32 sums for the float matrices
/// (what the step's precision would pick on these cards) the attention core of the
/// quantized model was 6.2e-2 and the experts of the float one 5.3e-2, which is why the
/// float matrices sum in f32. A row whose choice of blocks was a near tie in the reference may
/// read other cells on the device; it is left out of the attention core's difference
/// ([`Compare`]), and at most one row of attention layers in a hundred may be.
#[test]
fn every_layer_of_wide_steps_matches_the_reference() {
    let Some(devices) = devices() else { return };
    every_layer_of_wide_steps_matches(devices);
}

/// [`every_layer_of_wide_steps_matches_the_reference`] on one Vulkan device
/// (`ARES_TEST_VULKAN`), in the kernels its prompts take (`ARES_TEST_VULKAN_PLAIN` for those
/// without cooperative matrices).
#[test]
fn every_layer_of_wide_steps_matches_the_reference_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    every_layer_of_wide_steps_matches(vec![device.clone()]);
}

fn every_layer_of_wide_steps_matches<D: GpuDevice + Clone>(devices: Vec<D>)
where
    D::Gpu: MixtureGpu,
{
    for (types, core_bound) in [(Types::Shipped, 2e-3), (Types::Quantized, 4e-2)] {
        let synthetic = Synthetic { types, ..model(11) };
        let gguf = open(
            &format!("wide-layers-{types:?}"),
            &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0),
        );
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        let reference = Reference::new(&c, &w);
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
        opts.model.part.max_rows = 256;
        let mut session =
            Session::open(&gguf, &c, &w, devices.clone(), opts).expect("the model opens");
        let present = c.experts().count as u32 / 2;
        session.fill(&mut |_| (0..present).collect()).expect("the tiers fill");
        let steps = [9usize, 64, 5, 256, 1, 17];
        let all = synthetic.shape.tokens(steps.iter().sum(), 3);
        let mut state = SequenceState::new(&c);
        let mut worst = [[0.0f64; 3]; 2];
        let (mut rows, mut same_picks, mut at) = (0, 0, 0);
        let (mut attention_rows, mut flipped) = (0, 0);
        for &count in &steps {
            let tokens = &all[at..at + count];
            let layers = expected(&reference, &c, &w, &state, tokens);
            let mut probe = Compare::new(&layers, &c, worst);
            session
                .step_probed(
                    &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                    &mut probe,
                )
                .unwrap();
            worst = probe.worst;
            rows += probe.rows;
            same_picks += probe.same_picks;
            attention_rows += probe.attention_rows;
            flipped += probe.flipped;
            let window = reference.window(&state, tokens, LogitRows::None).unwrap();
            reference.commit(&mut state, &window, count).unwrap();
            at += count;
        }
        eprintln!(
            "  {types:?}, {} device(s): recurrent layers: core {:.2e}, experts {:.2e}, residual \
             {:.2e}; attention layers: core {:.2e}, experts {:.2e}, residual {:.2e}; \
             {same_picks} of {rows} rows of layers with the reference's experts; {flipped} of \
             {attention_rows} rows of attention layers read other blocks at a near tie",
            devices.len(),
            worst[0][0],
            worst[0][1],
            worst[0][2],
            worst[1][0],
            worst[1][1],
            worst[1][2],
        );
        assert!(worst[0][0] < core_bound, "recurrent core {:.2e}", worst[0][0]);
        assert!(worst[1][0] < core_bound.max(3e-2), "attention core {:.2e}", worst[1][0]);
        // With quantized dense matrices the 8-bit activations of the products move the
        // router's input a little, and a row whose picks flip at a near tie gets other
        // experts: the error of the experts' output is that of those rows.
        let (experts, residual, picks) =
            if types == Types::Quantized { (0.3, 6e-2, 94) } else { (8e-2, 4e-2, 97) };
        for kind in &worst {
            assert!(kind[1] < experts, "experts {:.2e}", kind[1]);
            assert!(kind[2] < residual, "residual {:.2e}", kind[2]);
        }
        assert!(same_picks * 100 >= rows * picks, "{same_picks} of {rows} routings");
        assert!(flipped * 100 <= attention_rows, "{flipped} of {attention_rows} rows flipped");
    }
}

/// The whole pass: the most likely token of every prompt row, the logits of
/// the last one, and greedy tokens after it.
#[test]
fn the_forward_pass_and_greedy_tokens_match_the_reference() {
    let Some(devices) = devices() else { return };
    let synthetic = model(5);
    let gguf = open("forward", &synthetic.bytes_with_experts(GgmlType::IQ2_XXS, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut session = session(&gguf, &c, &w, devices.clone(), CacheFormat::Q8);
    let mut state = SequenceState::new(&c);
    let prompt = synthetic.shape.tokens(40, 9);
    let (mut same, mut worst, mut last) = (0, 0.0f64, (0u32, 0u32));
    for tokens in prompt.chunks(8) {
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        for (row, pick) in picks.iter().enumerate() {
            let want = window.logits_of(row).unwrap();
            let got = session.logits(row).unwrap();
            worst = worst.max(rel_rms(got, want));
            same += usize::from(*pick == arg_max(want));
            last = (*pick, arg_max(want));
        }
        reference.commit(&mut state, &window, tokens.len()).unwrap();
    }
    // Greedy tokens: each side continues its own text.
    let n_new = 24;
    let (mut ours, mut theirs) = (vec![last.0], vec![last.1]);
    for _ in 1..n_new {
        let token = [*ours.last().unwrap()];
        let picks = session
            .step(&[Rows { slot: 0, tokens: &token, direct: true, wanted: Wanted::Last }])
            .unwrap();
        ours.push(picks[0]);
        let token = [*theirs.last().unwrap()];
        let window = reference.window(&state, &token, LogitRows::Last).unwrap();
        theirs.push(arg_max(window.logits_of(0).unwrap()));
        reference.commit(&mut state, &window, 1).unwrap();
    }
    let equal = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
    eprintln!(
        "  {} device(s): the most likely token is the reference's in {same} of {} prompt rows, \
         logits differ by at most {worst:.2e} (relative RMS); {equal} of {n_new} greedy tokens \
         before the first difference",
        devices.len(),
        prompt.len(),
    );
    assert!(worst < 0.15, "logits {worst:.2e}");
    assert!(same * 10 >= prompt.len() * 9, "{same} of {} rows", prompt.len());
}

/// Two devices that can write each other's memory and share every layer time the second
/// device's role at load when the spread names none (`roles.rs`): computing a share of the
/// recurrent heads and the shared expert, and holding experts only. Each is timed in a
/// decode step and a wide step, the faster of the two together is kept and placed, and the
/// model placed that way reads a prompt as the reference does. (Two devices only; the
/// spread of the other tests is ignored.)
#[test]
fn the_second_devices_role_is_timed_at_load() {
    let Some(devices) = devices() else { return };
    if devices.len() != 2 {
        eprintln!("skipped: two devices");
        return;
    }
    // With peer access or without: then through page-locked host memory.
    let route = Route::between(&devices).unwrap();
    eprintln!("  the devices exchange by the route {route:?}");
    let synthetic = model(5);
    let gguf = open("roles", &synthetic.bytes_with_experts(GgmlType::IQ2_XXS, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut opts = options(2, c.n_layer, CacheFormat::Q8);
    opts.model.spread = Spread::Tensor {
        mixer: None,
        core_share: None,
        shared_on_mixer: None,
        worker_shares: None,
    };
    opts.model.bounds = None;
    opts.model.part.max_rows = 64;
    let mut session = Session::open(&gguf, &c, &w, devices, opts).expect("the model opens");
    let tensor = session.placement().tensor.clone().expect("both devices on every layer");
    assert_eq!(tensor.route, route);
    let trial = session.placement().trial.clone().expect("the roles were timed");
    let choice = |t: &ares_model::qwen4exp::device::RoleTime| t.choice.clone().unwrap();
    for time in &trial.times {
        eprintln!(
            "  core share {:.3}, the shared expert on the {}: decode {:.3} ms, a step of {} rows \
             {:.2} ms",
            choice(time).core_share,
            if choice(time).shared_on_mixer { "mixer" } else { "worker" },
            time.decode.as_secs_f64() * 1e3,
            trial.wide_rows,
            time.wide.unwrap_or_default().as_secs_f64() * 1e3
        );
    }
    let kept = trial.kept.clone().expect("two devices on every layer");
    eprintln!("  kept core share {:.3}, trial {:.2} s", kept.core_share, trial.took.as_secs_f64());
    assert_eq!(trial.times.len(), 2, "both roles fit the cards: {trial:?}");
    assert_eq!(trial.wide_rows, 64);
    assert!(trial.times.iter().all(|t| t.wide.is_some()), "{trial:?}");
    assert!(choice(&trial.times[0]).core_share < 1.0 && !choice(&trial.times[0]).shared_on_mixer);
    assert!(choice(&trial.times[1]).core_share == 1.0 && choice(&trial.times[1]).shared_on_mixer);
    let fastest = trial.times.iter().min_by(|a, b| a.cost().total_cmp(&b.cost())).unwrap();
    assert_eq!(trial.kept, fastest.choice);
    assert_eq!(tensor.choice, kept);
    // The model as placed: a prompt in slices of the decode kernels and a wide step.
    let n_expert = c.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
    let mut state = SequenceState::new(&c);
    let prompt = synthetic.shape.tokens(8 + 40, 9);
    let mut worst = 0.0f64;
    for tokens in [&prompt[..8], &prompt[8..]] {
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        let want = window.logits_of(tokens.len() - 1).unwrap();
        let error = rel_rms(session.logits(0).unwrap(), want);
        assert!(is_near_best(picks[0], want, error), "the most likely token after the slice");
        worst = worst.max(error);
        reference.commit(&mut state, &window, tokens.len()).unwrap();
    }
    eprintln!("  the logits of the last rows differ by at most {worst:.2e} (relative RMS)");
    assert!(worst < 0.15, "logits {worst:.2e}");
}

/// A prompt read in slices of eight rows and greedy tokens after it on `session`, against the
/// reference: the prompt rows whose most likely token is the reference's, the worst relative
/// RMS of their logits, and the greedy tokens (each side continuing its own text, the
/// reference's beside).
fn prompt_and_greedy(
    session: &mut Session<'_, ares_gpu::Cuda>,
    reference: &Reference<'_, '_>,
    c: &Config,
    prompt: &[u32],
    n_new: usize,
) -> (usize, f64, Vec<u32>, Vec<u32>) {
    let mut state = SequenceState::new(c);
    let (mut same, mut worst, mut last) = (0, 0.0f64, (0u32, 0u32));
    for tokens in prompt.chunks(8) {
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        for (row, pick) in picks.iter().enumerate() {
            let want = window.logits_of(row).unwrap();
            worst = worst.max(rel_rms(session.logits(row).unwrap(), want));
            same += usize::from(*pick == arg_max(want));
            last = (*pick, arg_max(want));
        }
        reference.commit(&mut state, &window, tokens.len()).unwrap();
    }
    let (mut ours, mut theirs) = (vec![last.0], vec![last.1]);
    for _ in 1..n_new {
        let token = [*ours.last().unwrap()];
        let picks = session
            .step(&[Rows { slot: 0, tokens: &token, direct: true, wanted: Wanted::Last }])
            .unwrap();
        ours.push(picks[0]);
        let token = [*theirs.last().unwrap()];
        let window = reference.window(&state, &token, LogitRows::Last).unwrap();
        theirs.push(arg_max(window.logits_of(0).unwrap()));
        reference.commit(&mut state, &window, 1).unwrap();
    }
    (same, worst, ours, theirs)
}

/// Three devices (`ARES_TEST_DEVICES` naming three) are placed by a trial at load when it is
/// asked for (`Spread::Trial`, `roles.rs`; by default three go by layers): the workers
/// computing shares of the recurrent heads by their read
/// speeds and the first of them the shared expert, the workers holding experts only, and the
/// split by layers, each timed in a decode step and a wide step; the least costly is kept. Each
/// worker exchanges with the mixer on the route of their pair. Every placement the trial timed
/// reads a prompt as the reference does, and all give the same greedy tokens as two devices on
/// every layer and one device alone. On a machine of two cards one of them is named twice
/// (`0,1,0`): two parts of one card cannot share every layer, so the trial refuses both
/// choices that do and times the split by layers alone.
#[test]
fn three_devices_are_placed_by_a_trial_and_every_split_gives_the_same_tokens() {
    let Some(devices) = devices() else { return };
    if devices.len() != 3 {
        eprintln!("skipped: three devices (ARES_TEST_DEVICES=0,1,0 on two cards)");
        return;
    }
    let synthetic = model(5);
    let gguf = open("three", &synthetic.bytes_with_experts(GgmlType::IQ2_XXS, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut opts = options(3, c.n_layer, CacheFormat::Q8);
    opts.model.bounds = None;
    opts.model.part.max_rows = 64;
    // Unasked, three devices take the split by layers without a trial of the roles; the
    // bounds of the split are timed, and the fastest of the splits timed is kept.
    opts.model.spread = Spread::Auto;
    let unasked = Session::open(&gguf, &c, &w, devices.clone(), opts.clone()).expect("it opens");
    let (tensor, trial) = (&unasked.placement().tensor, &unasked.placement().trial);
    assert!(tensor.is_none() && trial.is_none(), "three devices by default: {tensor:?}, {trial:?}");
    let layers = unasked.placement().layers.clone().expect("the bounds of three devices are timed");
    for (bounds, time) in &layers.times {
        eprintln!(
            "  layers {bounds:?}: a step {:.2} ms",
            time.wide.unwrap_or(time.decode).as_secs_f64() * 1e3
        );
    }
    for (bounds, why) in &layers.refused {
        eprintln!("  layers {bounds:?} refused: {why}");
    }
    eprintln!("  kept the layers {:?} (trial {:.2} s)", layers.bounds, layers.took.as_secs_f64());
    assert!(layers.times.iter().any(|(bounds, _)| *bounds == layers.bounds), "{layers:?}");
    let kept: Vec<usize> = unasked.placement().devices.iter().map(|d| d.layers.start).collect();
    assert_eq!(kept, layers.bounds[..3], "the placement is at the bounds kept");
    drop(unasked);
    opts.model.spread = Spread::Trial;
    let placed = Session::open(&gguf, &c, &w, devices.clone(), opts.clone()).expect("it opens");
    let placement = placed.placement().clone();
    drop(placed);
    let trial = placement.trial.clone().expect("three devices are timed");
    let label = |choice: &Option<ares_model::qwen4exp::device::TensorChoice>| match choice {
        None => "by layers".to_owned(),
        Some(c) => format!(
            "mixer {}, core share {:.3}, workers {:?}, shared expert on the {}",
            c.mixer,
            c.core_share,
            c.worker_shares,
            if c.shared_on_mixer { "mixer" } else { "first worker" }
        ),
    };
    for time in &trial.times {
        eprintln!(
            "  {}: decode {:.3} ms, a step of {} rows {:.2} ms",
            label(&time.choice),
            time.decode.as_secs_f64() * 1e3,
            trial.wide_rows,
            time.wide.unwrap_or_default().as_secs_f64() * 1e3
        );
    }
    for (choice, why) in &trial.refused {
        eprintln!("  {} refused: {why}", label(choice));
    }
    eprintln!("  kept {} (trial {:.2} s)", label(&trial.kept), trial.took.as_secs_f64());
    let ordinals: Vec<u32> = devices.iter().map(|d| d.ordinal()).collect();
    let twice = (1..ordinals.len()).any(|i| ordinals[..i].contains(&ordinals[i]));
    if twice {
        // Two parts of one card on every layer wait for each other (the mixer's read holds
        // the card while it waits for the other part's flags): the trial refuses both choices
        // that share every layer and times the split by layers alone, and a load asked to
        // share every layer is refused.
        assert_eq!(trial.times.len(), 1, "{trial:?}");
        assert_eq!(trial.refused.len(), 2, "{trial:?}");
        for (choice, why) in &trial.refused {
            assert!(choice.is_some() && why.contains("twice"), "{why}");
        }
        let mut asked = opts.clone();
        asked.model.spread = Spread::Tensor {
            mixer: Some(0),
            core_share: Some(0.5),
            shared_on_mixer: Some(false),
            worker_shares: None,
        };
        let Err(refused) = Session::open(&gguf, &c, &w, devices.clone(), asked) else {
            panic!("a load asked to share every layer opens with one card named twice");
        };
        assert!(refused.to_string().contains("twice"), "{refused}");
    } else {
        assert_eq!(trial.times.len(), 3, "the three choices fit: {trial:?}");
        let shares = trial.times[0].choice.clone().expect("the workers' shares first");
        assert_eq!(shares.worker_shares.len(), 2, "{shares:?}");
        assert!((shares.worker_shares.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{shares:?}");
    }
    assert!(trial.times.iter().any(|t| t.choice.is_none()), "the split by layers is timed");
    let fastest = trial.times.iter().min_by(|a, b| a.cost().total_cmp(&b.cost())).unwrap();
    assert_eq!(trial.kept, fastest.choice);
    assert_eq!(placement.tensor.as_ref().map(|t| t.choice.clone()), trial.kept);

    // Every placement the trial timed, pinned, then two devices on every layer and one alone.
    let mut runs: Vec<(String, Vec<u32>)> = Vec::new();
    let prompt = synthetic.shape.tokens(40, 9);
    let n_expert = c.experts().count as u32;
    let mut placements: Vec<(String, Vec<Device>, Spread)> = trial
        .times
        .iter()
        .map(|t| {
            let spread = match &t.choice {
                None => Spread::Layers,
                Some(choice) => Spread::Tensor {
                    mixer: Some(choice.mixer),
                    core_share: Some(choice.core_share),
                    shared_on_mixer: Some(choice.shared_on_mixer),
                    worker_shares: Some(choice.worker_shares.clone()),
                },
            };
            (label(&t.choice), devices.clone(), spread)
        })
        .collect();
    let two = Spread::Tensor {
        mixer: Some(0),
        core_share: Some(0.5),
        shared_on_mixer: Some(false),
        worker_shares: None,
    };
    placements.push(("two devices on every layer".into(), devices[..2].to_vec(), two));
    placements.push(("one device".into(), devices[..1].to_vec(), Spread::Layers));
    for (what, on, spread) in placements {
        let mut opts = options(on.len(), c.n_layer, CacheFormat::Q8);
        (opts.model.spread, opts.model.bounds) = (spread, None);
        let mut session = Session::open(&gguf, &c, &w, on, opts).expect("it opens");
        if let Some(tensor) = &session.placement().tensor {
            for worker in session.placement().workers() {
                let pair = Route::pair(&devices[tensor.mixer], &devices[worker]).unwrap();
                assert_eq!(tensor.route_of(worker), pair, "{what}: worker {worker}");
            }
            eprintln!("  {what}: routes with the mixer {:?}", tensor.routes);
        }
        session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
        let (same, worst, ours, theirs) =
            prompt_and_greedy(&mut session, &reference, &c, &prompt, 24);
        let equal = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
        eprintln!(
            "  {what}: the most likely token is the reference's in {same} of {} prompt rows, \
             logits within {worst:.2e}; {equal} of {} greedy tokens the reference's; {ours:?}",
            prompt.len(),
            ours.len()
        );
        assert!(worst < 0.15, "{what}: logits {worst:.2e}");
        assert!(same * 10 >= prompt.len() * 9, "{what}: {same} of {} rows", prompt.len());
        runs.push((what, ours));
    }
    for (what, tokens) in &runs[1..] {
        assert_eq!(tokens, &runs[0].1, "{what} against {}", runs[0].0);
    }
}

/// With a directory to keep it in, the first load times the roles and writes what it
/// kept; the next load of the same model on the same cards takes it from there and
/// times nothing; a file that is not whole is measured again. (Two devices only.)
#[test]
fn the_second_devices_role_is_remembered_between_loads() {
    let Some(devices) = devices() else { return };
    if devices.len() != 2 {
        eprintln!("skipped: two devices");
        return;
    }
    // With peer access or without: then through page-locked host memory.
    let route = Route::between(&devices).unwrap();
    eprintln!("  the devices exchange by the route {route:?}");
    let synthetic = model(5);
    let gguf = open("roles-kept", &synthetic.bytes_with_experts(GgmlType::IQ2_XXS, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let dir = common::TempDir::new("roles");
    let mut opts = options(2, c.n_layer, CacheFormat::Q8);
    opts.model.spread = Spread::Tensor {
        mixer: None,
        core_share: None,
        shared_on_mixer: None,
        worker_shares: None,
    };
    opts.model.bounds = None;
    opts.model.part.max_rows = 64;
    opts.model.roles_dir = Some(dir.path().to_owned());
    let trial_of = |opts: &SessionOptions| {
        let session = Session::open(&gguf, &c, &w, devices.clone(), opts.clone()).unwrap();
        let placement = session.placement().clone();
        let tensor = placement.tensor.expect("both devices on every layer");
        assert_eq!(Some(Some(tensor.choice)), placement.trial.as_ref().map(|t| t.kept.clone()));
        placement.trial.expect("the roles were timed or remembered")
    };
    let first = trial_of(&opts);
    let RoleMemory::Written(path) = &first.memory else { panic!("{:?}", first.memory) };
    assert_eq!(path.extension().and_then(|e| e.to_str()), Some("roles"));
    let second = trial_of(&opts);
    assert_eq!(second.memory, RoleMemory::Remembered(path.clone()));
    assert_eq!((second.kept, &second.times), (first.kept, &first.times));
    std::fs::write(path, "ares roles 2\nkept 0\n").unwrap();
    let third = trial_of(&opts);
    assert_eq!(third.memory, RoleMemory::Written(path.clone()), "measured again");
    // Without a directory it is timed at every load.
    opts.model.roles_dir = None;
    assert_eq!(trial_of(&opts).memory, RoleMemory::None);
}

/// Two devices that share every layer give every expert the same owner at two loads between
/// which a buffer of 1 GiB on the second took memory that was free at the first (#167): the
/// share of the experts follows the room each device would have with nothing else on it, not
/// the free memory. (Two devices only.)
#[test]
fn the_experts_owners_do_not_follow_the_free_vram() {
    let Some(devices) = devices() else { return };
    if devices.len() != 2 {
        eprintln!("skipped: two devices");
        return;
    }
    let synthetic = model(5);
    let gguf = open("owners-kept", &synthetic.bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let mut opts = options(2, c.n_layer, CacheFormat::Q8);
    opts.model.spread = Spread::Tensor {
        mixer: Some(0),
        core_share: Some(0.5),
        shared_on_mixer: Some(false),
        worker_shares: None,
    };
    opts.model.bounds = None;
    let owners = || {
        let session = Session::open(&gguf, &c, &w, devices.clone(), opts.clone()).unwrap();
        let placement = session.placement();
        let share =
            placement.tensor.as_ref().expect("both devices on every layer").expert_share.clone();
        (share, placement.owners(&c))
    };
    let first = owners();
    let held = ares_cuda::DeviceBuffer::new(&devices[1], 1 << 30).unwrap();
    let second = owners();
    drop(held);
    eprintln!("  the shares of the experts {:?} and {:?}", first.0, second.0);
    assert_eq!(first, second);
}

/// What every layer of a step gave, for [`picks_that_are_not_the_references_are_near_ties`]:
/// the residual after it, the output of its core and the experts each row picked. The layers
/// read the device's own residual, as in a run.
#[derive(Default)]
struct Chain {
    residuals: Vec<Vec<f32>>,
    cores: Vec<Vec<f32>>,
    picks: Vec<Vec<Vec<u32>>>,
}

impl Probe for Chain {
    fn before(&mut self, _layer: usize) -> Option<Vec<f32>> {
        None
    }

    fn after(&mut self, _layer: usize, out: LayerOut<'_>) {
        self.residuals.push(out.residual.to_vec());
        self.cores.push(out.core.to_vec());
        self.picks.push(out.picks);
    }
}

/// The router's logits of one row sorted down, and their RMS.
fn sorted_logits(logits: &[f32]) -> (Vec<f32>, f64) {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let rms =
        (logits.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / logits.len() as f64).sqrt();
    (sorted, rms.max(1e-30))
}

/// #168: the made-up models of `models_of_other_expert_types_answer_as_the_reference_in_every_
/// placement` read the runtime's prompt of 200 rows on one device in steps of 64 rows (the
/// many-row kernels) and of eight (the decode kernels), every layer reading the device's own
/// residual, every miss uploaded. Where a row of a layer picks other experts than the
/// reference, the reference's router is run on what the device computed in front of it (its
/// residual entering the layer and its core's output): the device's picks must be that
/// router's up to a near tie of its own logits (a kernel that computed the layer wrongly would
/// pick against them). Prints, per model and steps, how many rows of layers part from the
/// reference, the first such, the margin of the reference's own logits there (the k-th
/// largest less the next, of their RMS) and how far the device's input to the router lies
/// from the reference's there: a small margin at an input that drifted by more is a near tie
/// of the router, which the judge of one step's error does not allow for.
#[test]
fn picks_that_are_not_the_references_are_near_ties() {
    let Some(devices) = devices() else { return };
    let devices = devices[..1].to_vec();
    let prompt: Vec<u32> = Shape::small().tokens(200, 5).into_iter().map(|t| t % 80 + 10).collect();
    let n = prompt.len();
    for (gate_ty, down_ty) in [(GgmlType::Q4_K, GgmlType::Q8_0), (GgmlType::BF16, GgmlType::Q4_0)] {
        let mut synthetic = model(1);
        synthetic.shape.n_expert = 48;
        synthetic.shape.expert_ff = (down_ty.block_values() as usize).max(64);
        let gguf = open(
            &format!("picks-{gate_ty}-{down_ty}"),
            &synthetic.bytes_with_experts(gate_ty, down_ty),
        );
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        let reference = Reference::new(&c, &w);
        let mut recorder = Recorder::default();
        let window = reference
            .window_observed(&SequenceState::new(&c), &prompt, LogitRows::None, &mut recorder)
            .unwrap();
        let k = c.experts().used;
        let n_embd = c.n_embd;
        let mut embedding = Vec::with_capacity(n * c.wide());
        for &token in &prompt {
            let mut row = vec![0.0f32; n_embd];
            w.token_embd.decode_row(token as usize, &mut row);
            for _ in 0..c.n_stream {
                embedding.extend_from_slice(&row);
            }
        }
        for (name, step) in [("steps of 64 rows", 64), ("steps of eight rows", 8)] {
            let mut opts = options(1, c.n_layer, CacheFormat::Q8);
            opts.model.serve = Serve::Stream;
            opts.model.part.max_rows = 64;
            opts.model.part.cells = 512;
            let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
            session.fill(&mut |_| Vec::new()).unwrap();
            // Per layer the device's residual, core output and picks of every row.
            let mut chain = vec![(Vec::new(), Vec::new(), Vec::<Vec<u32>>::new()); c.n_layer];
            for at in (0..n).step_by(step) {
                let tokens = &prompt[at..(at + step).min(n)];
                let mut probe = Chain::default();
                session
                    .step_probed(
                        &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                        &mut probe,
                    )
                    .unwrap();
                for (layer, kept) in chain.iter_mut().enumerate() {
                    kept.0.extend_from_slice(&probe.residuals[layer]);
                    kept.1.extend_from_slice(&probe.cores[layer]);
                    kept.2.extend(probe.picks[layer].iter().cloned());
                }
            }
            let (mut parted, mut first, mut against) = (0, None, Vec::new());
            let mut margins = Vec::new();
            for layer in 0..c.n_layer {
                let picks = &chain[layer].2;
                let parts: Vec<usize> = (0..n)
                    .filter(|&row| {
                        let mut got = picks[row].clone();
                        let mut want = recorder.routing[&(layer, row)].0.clone();
                        got.sort_unstable();
                        want.sort_unstable();
                        got != want
                    })
                    .collect();
                if parts.is_empty() {
                    continue;
                }
                parted += parts.len();
                // The reference's router on the reference's input, and on the device's.
                let m_want = recorder.tensor_of(Some(layer), "ffn_in").unwrap();
                let want_logits = reference.router_logits(layer, m_want, n);
                // In the n-gram layer the core reads the residual behind the n-gram block,
                // which the reference computes from the device's residual too.
                let own = {
                    let input = if layer == 0 { &embedding } else { &chain[layer - 1].0 };
                    let ngram =
                        reference.after_ngram(layer, &SequenceState::new(&c), &prompt, input);
                    let mid = reference.after_core(
                        layer,
                        ngram.as_ref().unwrap_or(input),
                        &chain[layer].1,
                        n,
                    );
                    let m = reference.expert_input(layer, &mid, n);
                    (reference.router_logits(layer, &m, n), m)
                };
                let e = c.experts().count;
                for &row in &parts {
                    let logits = &want_logits[row * e..(row + 1) * e];
                    let (sorted, rms) = sorted_logits(logits);
                    let margin = f64::from(sorted[k - 1] - sorted[k]) / rms;
                    let (own_logits, m) = &own;
                    let own_row = &own_logits[row * e..(row + 1) * e];
                    let (own_sorted, own_rms) = sorted_logits(own_row);
                    // The device's lowest pick against the k-th largest of its own logits.
                    let lowest = chain[layer].2[row]
                        .iter()
                        .map(|&id| own_row[id as usize])
                        .fold(f32::MAX, f32::min);
                    let gap = f64::from(own_sorted[k - 1] - lowest) / own_rms;
                    against.push(gap);
                    let at = row * n_embd..(row + 1) * n_embd;
                    let drift = rel_rms(&m[at.clone()], &m_want[at]);
                    margins.push(margin);
                    first.get_or_insert((layer, row, margin, drift));
                }
            }
            margins.sort_by(f64::total_cmp);
            against.sort_by(f64::total_cmp);
            eprintln!(
                "PICKS {gate_ty} and {down_ty}, {name}: {parted} of {} rows of layers pick other \
                 experts than the reference; the first (layer, row, the reference's margin, the \
                 router input's drift) {first:?}; the reference's margins there: median {:.3}, \
                 largest {:.3}; the device's picks behind its own router's by at most {:.2e} of \
                 the RMS",
                n * c.n_layer,
                margins.get(margins.len() / 2).copied().unwrap_or(0.0),
                margins.last().copied().unwrap_or(0.0),
                against.last().copied().unwrap_or(0.0),
            );
            assert!(window.trunk_out.iter().all(|v| v.is_finite()));
            assert!(
                against.last().is_none_or(|gap| *gap < 1e-2),
                "{gate_ty} and {down_ty}, {name}: a pick against the router's own logits"
            );
        }
    }
}

/// The slices of a prompt of 9, 64 and 256 rows run on the many-row kernels, with half of
/// every layer's experts without a slot, and what follows them (a step of a few rows and
/// single tokens) continues from the state they left. The dense products take int8
/// activations (`Precision::Fast` on these cards) or f16 ones (`Precision::Exact`). The
/// experts a layer misses pass through transit: with room for all of them at once, with
/// four transit slots (several rounds a layer, from RAM and from the file, and what the
/// heat ranks high takes a slot of the tier afterwards), and, with a tier that holds only
/// what a decode step needs, without transit: then they come into the layer's slots in
/// batches, each giving way to the one after it.
#[test]
fn steps_wider_than_eight_rows_match_the_reference() {
    let Some(devices) = devices() else { return };
    for (precision, slots) in [
        (Precision::Fast, Slots::Plenty),
        (Precision::Exact, Slots::Plenty),
        (Precision::Exact, Slots::Transit),
        (Precision::Exact, Slots::Few),
    ] {
        wide_steps(&devices, precision, slots);
    }
}

/// [`steps_wider_than_eight_rows_match_the_reference`] on one Vulkan device
/// (`ARES_TEST_VULKAN`).
#[test]
fn steps_wider_than_eight_rows_match_the_reference_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    for (precision, slots) in [
        (Precision::Fast, Slots::Plenty),
        (Precision::Exact, Slots::Plenty),
        (Precision::Exact, Slots::Transit),
        (Precision::Exact, Slots::Few),
    ] {
        wide_steps(std::slice::from_ref(device), precision, slots);
    }
}

/// The slots a store of the wide steps' test has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slots {
    /// What the placement gives, and half of the experts in them.
    Plenty,
    /// What a decode step needs in every layer and four transit slots.
    Transit,
    /// What a decode step needs in every layer and nothing else: no transit.
    Few,
}

fn wide_steps<D: GpuDevice + Clone>(devices: &[D], precision: Precision, slots: Slots)
where
    D::Gpu: MixtureGpu,
{
    let few_slots = slots != Slots::Plenty;
    let synthetic = Synthetic { types: Types::Quantized, ..model(23) };
    let gguf = open("wide", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.part.max_rows = 256;
    opts.model.part.precision = precision;
    if few_slots {
        // The least the store gives a layer: the experts of a step of eight rows.
        let shape = ExpertShape {
            n_embd: c.n_embd as u32,
            n_ff: c.experts().ff as u32,
            n_experts: c.experts().count as u32,
            top_k: c.experts().used as u32,
            gate_ty: GgmlType::IQ2_S,
            down_ty: GgmlType::Q2_0,
        };
        let layers = layers_per_device(c.n_layer, devices.len()) as u64;
        let transit = if slots == Slots::Transit { 4 } else { 0 };
        opts.model.slot_bytes =
            Some((layers * u64::from(8 * shape.top_k) + transit) * shape.slot_bytes().unwrap());
        opts.model.transit = Some(transit as u32);
    }
    opts.model.part.cells = 512;
    let mut session =
        Session::open(&gguf, &c, &w, devices.to_vec(), opts).expect("the model opens");
    let present = if few_slots { 6 } else { c.experts().count as u32 / 2 };
    session.fill(&mut |_| (0..present).collect()).expect("the tiers fill");
    let mut state = SequenceState::new(&c);
    let prompt = synthetic.shape.tokens(9 + 64 + 256 + 3, 9);
    let (mut at, mut worst, mut token) = (0, 0.0f64, 0u32);
    for rows in [9, 64, 256, 3] {
        let tokens = &prompt[at..at + rows];
        at += rows;
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        let want = window.logits_of(rows - 1).unwrap();
        let error = rel_rms(session.logits(0).unwrap(), want);
        eprintln!(
            "  {precision:?}, {slots:?}, {rows} rows: logits of the last row differ by {error:.2e} \
             (relative RMS)"
        );
        assert!(is_near_best(picks[0], want, error), "the most likely token after {at} tokens");
        worst = worst.max(error);
        token = picks[0];
        reference.commit(&mut state, &window, rows).unwrap();
    }
    let wide = session.take_wide_stats();
    eprintln!(
        "  {} layers of wide steps: {} experts picked, {} of them without a slot, {} more rounds",
        wide.layers, wide.picked, wide.missing, wide.extra_rounds
    );
    assert!(wide.missing > 0, "no expert was missing: the test brings none");
    if few_slots {
        assert!(wide.extra_rounds > wide.layers, "the misses came in one batch: {wide:?}");
    }
    let stats = session.take_store_stats();
    eprintln!(
        "  transit: {} experts ({} from RAM, {} read from the file, {} read ahead), {} took a \
         slot afterwards, {} stayed in RAM; into slots: {} uploads, {} evictions",
        stats.transit_uploads,
        stats.transit_from_ram,
        stats.transit_reads,
        stats.transit_ahead_reads,
        stats.transit_adopted,
        stats.transit_admitted,
        stats.uploads,
        stats.evictions,
    );
    match slots {
        Slots::Few => assert_eq!(stats.transit_uploads, 0, "a tier at its floor has no transit"),
        Slots::Plenty => assert!(stats.transit_uploads > 0, "{stats:?}"),
        Slots::Transit => {
            assert!(stats.transit_from_ram > 0 && stats.transit_reads > 0, "{stats:?}");
            assert!(stats.transit_adopted > 0 && stats.evictions > 0, "{stats:?}");
        }
    }
    // The quantized dense matrices cost the 8-bit activations of their products, and the
    // rounding of a step is not the same from run to run: the many-row kernels add a row's
    // experts in the order they finish, and the misses come in rounds as transit brings them.
    // The 8-bit activation codes of the Fast precision make a difference of rounding one of
    // tenths in this made-up model (2026-11-27, RTX 4070, six runs: the last row after the
    // 256-row step 0.133 to 0.215 in Fast, at most 0.049 in Exact; the first step of 9 rows
    // 3.8e-2 or 5.3e-2 in Fast, 3.8e-3 or 2.4e-2 in Exact with transit). Each pick is a near
    // tie of the reference's at the measured error (above).
    let bound = if precision == Precision::Fast { 0.3 } else { 0.1 };
    assert!(worst < bound, "logits {worst:.2e}");
    // Single tokens go on from the state the wide steps left.
    for _ in 0..8 {
        let picks = session
            .step(&[Rows { slot: 0, tokens: &[token], direct: true, wanted: Wanted::Last }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, &[token], LogitRows::Last).unwrap();
        let want = window.logits_of(0).unwrap();
        let error = rel_rms(session.logits(0).unwrap(), want);
        assert!(is_near_best(picks[0], want, error), "a single token after the wide steps");
        reference.commit(&mut state, &window, 1).unwrap();
        token = arg_max(want);
    }
}

/// A draft window leaves the state untouched and its commit advances it by
/// the accepted rows: the logits afterwards are those of the same tokens run
/// as certain rows.
#[test]
fn windows_and_commits_give_what_certain_rows_give() {
    let Some(devices) = devices() else { return };
    let synthetic = model(23);
    let gguf = open("windows", &synthetic.bytes_with_experts(GgmlType::IQ1_M, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let mut session = session(&gguf, &c, &w, devices.clone(), CacheFormat::Q8);
    let text = synthetic.shape.tokens(40, 17);
    let wrong = synthetic.shape.tokens(80, 18);

    // The text as certain rows, one step per token after a first step of 8.
    let mut plain = Vec::new();
    let rows = |tokens| Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last };
    session.step(&[rows(&text[..8])]).unwrap();
    for at in 8..text.len() {
        session.step(&[rows(&text[at..at + 1])]).unwrap();
        plain.push(session.logits(0).unwrap().to_vec());
    }

    // The same text through windows: the newest token and drafts, of which
    // the first few are the text's and the rest are not.
    session.restart(0).unwrap();
    session.step(&[rows(&text[..8])]).unwrap();
    let mut at = 8;
    let mut worst = 0.0f64;
    let mut windows = 0;
    for (round, right) in [3usize, 0, 5, 1, 7, 2, 4, 0, 6].into_iter().cycle().enumerate() {
        let drafts = 1 + round % 7;
        if at + right.min(drafts) + 1 > text.len() {
            break;
        }
        let right = right.min(drafts);
        // The newest token, `right` drafts that are the text's, the others wrong.
        let mut tokens = text[at..at + 1 + right].to_vec();
        tokens.extend(wrong[at..at + drafts - right].iter().map(|t| (t + 1) % c.n_vocab as u32));
        session
            .step(&[Rows { slot: 0, tokens: &tokens, direct: false, wanted: Wanted::All }])
            .unwrap();
        // Rows 0..=right computed the text's cells from the committed state.
        for row in 0..=right {
            let got = session.logits(row).unwrap();
            worst = worst.max(rel_rms(got, &plain[at + row - 8]));
        }
        session.accept(&[1 + right as u32]).unwrap();
        at += 1 + right;
        windows += 1;
    }
    eprintln!(
        "  {} device(s): {windows} windows up to cell {at}: logits of the accepted rows differ \
         from those of certain rows by at most {worst:.2e} (relative RMS)",
        devices.len()
    );
    assert!(windows >= 8 && at >= 30);
    // The rows of a window share launches with other rows than a single
    // certain row does, which changes the rounding of the 8-bit activations.
    assert!(worst < 5e-2, "{worst:.2e}");
}

/// Runs a text on a session where half of every layer's experts have a slot
/// (what a step of eight rows can need at most), with misses served as
/// `serve` says, and returns the largest relative RMS difference of a row's
/// logits from a run with every expert in its slot.
fn run_with_misses<D: GpuDevice + Clone>(devices: &[D], serve: Serve) -> f64
where
    D::Gpu: MixtureGpu,
{
    run_with_misses_tuned(devices, serve, "", |_, _| {}).0
}

/// [`run_with_misses`] with the options of the run with misses as `tune` makes them (from
/// the model's configuration), and what its store counted.
fn run_with_misses_tuned<D: GpuDevice + Clone>(
    devices: &[D],
    serve: Serve,
    tag: &str,
    tune: impl Fn(&Config, &mut SessionOptions),
) -> (f64, StoreStats)
where
    D::Gpu: MixtureGpu,
{
    let synthetic = model(31);
    let name = format!("misses-{serve:?}{tag}");
    let gguf = open(&name, &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(56, 29);
    let run = |session: &mut Session<'_, D::Gpu>| -> Vec<Vec<f32>> {
        let mut logits = Vec::new();
        for tokens in text[..40].chunks(8) {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }]).unwrap();
            logits.extend((0..tokens.len()).map(|row| session.logits(row).unwrap().to_vec()));
        }
        for token in text[40..].chunks(1) {
            session
                .step(&[Rows { slot: 0, tokens: token, direct: true, wanted: Wanted::Last }])
                .unwrap();
            logits.push(session.logits(0).unwrap().to_vec());
        }
        logits
    };
    let want = run(&mut session(&gguf, &c, &w, devices.to_vec(), CacheFormat::Q8));

    let slots = c.experts().used * 8;
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let layers_per_device = layers_per_device(c.n_layer, devices.len());
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.slot_bytes = Some((slots * layers_per_device) as u64 * shape.slot_bytes().unwrap());
    opts.model.serve = serve;
    tune(&c, &mut opts);
    let mut session = Session::open(&gguf, &c, &w, devices.to_vec(), opts).unwrap();
    let n_expert = c.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).unwrap();
    session.take_store_stats();
    let got = run(&mut session);
    let stats = session.take_store_stats();
    let errors: Vec<f64> = got.iter().zip(&want).map(|(g, w)| rel_rms(g, w)).collect();
    let worst = errors.iter().copied().fold(0.0f64, f64::max);
    let misses = stats.picks - stats.hits;
    eprintln!(
        "  {} device(s), {serve:?}: {misses} of {} picks had no slot, {} of them computed on the \
         CPU ({} uploads, {} promotions between steps, {} copies down); logits differ from a run \
         without misses by at most {worst:.2e} (relative RMS)",
        devices.len(),
        stats.picks,
        stats.cpu_experts,
        stats.uploads,
        stats.promotions,
        stats.demotions,
    );
    if let Some(first) = errors.iter().position(|e| *e > 1e-2) {
        let all: Vec<String> = errors.iter().map(|e| format!("{e:.0e}")).collect();
        eprintln!("  the first row that is off is row {first}; all rows: {}", all.join(" "));
    }
    assert!(misses > 100, "the run was to miss experts: {misses}");
    match serve {
        Serve::Stream => assert_eq!(stats.cpu_experts, 0),
        Serve::Cpu => assert_eq!(stats.cpu_experts, misses),
        Serve::Measured => {}
    }
    (worst, stats)
}

/// An expert that is in no slot when its layer runs is uploaded and waited
/// for on the device: the logits are, to the bit, those of a run with every
/// expert in its slot.
#[test]
fn experts_uploaded_for_a_step_change_nothing() {
    let Some(devices) = devices() else { return };
    let worst = run_with_misses(&devices, Serve::Stream);
    assert_eq!(worst, 0.0);
}

/// [`experts_uploaded_for_a_step_change_nothing`] on one Vulkan device (`ARES_TEST_VULKAN`),
/// whose kernels cannot wait for a missing expert: the step is split at each layer's experts
/// and the host hands them the layer's misses first (#214). The same bits as a run with every
/// expert in its slot.
#[test]
fn experts_uploaded_for_a_step_change_nothing_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    let worst = run_with_misses(std::slice::from_ref(device), Serve::Stream);
    assert_eq!(worst, 0.0);
}

/// An expert that is in no slot but in the RAM tier is read there by the decode kernels, over
/// the link (#219): no upload, no job of the CPU, and the logits are, to the bit, those of a
/// run with every expert in its slot (the same products in the same order, from the same
/// bytes). Steps of eight rows and of one.
#[test]
fn experts_read_where_they_lie_in_ram_change_nothing() {
    let Some(devices) = devices() else { return };
    let (worst, stats) = run_with_misses_tuned(&devices, Serve::Stream, "-in-ram", |_, o| {
        o.model.in_ram = InRam::Always;
    });
    eprintln!(
        "  read where they lie: {}, records published: {}",
        stats.far_reads, stats.far_published
    );
    assert!(stats.far_reads > 100, "{stats:?}");
    assert_eq!(stats.uploads, 0, "{stats:?}");
    assert_eq!(worst, 0.0);
}

/// The same with a RAM tier of four slots a layer (review of #219): steps of eight rows pick
/// more experts of the file than the reserve leaves room for, so records of what a layer did
/// not pick give way in the step and what its slots cannot hold as records is uploaded. The
/// steps end, and the logits are still those of a run with every expert in a slot, to the bit.
#[test]
fn experts_read_in_ram_with_a_small_tier_change_nothing() {
    let Some(devices) = devices() else { return };
    let (worst, stats) = run_with_misses_tuned(&devices, Serve::Stream, "-in-small-ram", |c, o| {
        let per_layer = if tensor().is_some() { devices.len() } else { 1 };
        o.ram_tier = Some((4 * c.n_layer * per_layer) as u64 * (64 << 10));
        o.model.in_ram = InRam::Always;
    });
    eprintln!(
        "  read where they lie: {}, records published: {}, withdrawn in a step: {}, uploads: {}",
        stats.far_reads, stats.far_published, stats.far_withdrawn_in_step, stats.uploads
    );
    assert!(stats.far_reads > 0, "{stats:?}");
    assert_eq!(worst, 0.0);
}

/// Decode steps whose layers run as CUDA graphs (#219) compute what the launches compute, to the
/// bit. Half of every layer's experts have a slot and every miss is uploaded, so the kernels of
/// a recorded piece wait on the device for experts the host brings while later pieces are
/// recorded: steps of 8, 4 and 1 rows give the same logits with the graphs as launched kernel by
/// kernel. On one device or split by layers the pieces ran as graphs, and only the first steps
/// of each shape made instances.
#[test]
fn decode_layers_as_graphs_change_no_bits() {
    let Some(devices) = devices() else { return };
    let synthetic = model(31);
    let gguf = open("graphs", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(64, 37);
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let slots = c.experts().count / 2 * layers_per_device(c.n_layer, devices.len());
    let run = |graphs: bool| {
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
        opts.model.slot_bytes = Some(slots as u64 * shape.slot_bytes().unwrap());
        opts.model.serve = Serve::Stream;
        let mut session = Session::open(&gguf, &c, &w, devices.to_vec(), opts).unwrap();
        session.set_graphs(graphs);
        let mut logits: Vec<Vec<u32>> = Vec::new();
        let mut step = |session: &mut Session<'_, _>, tokens: &[u32]| {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }]).unwrap();
            for row in 0..tokens.len() {
                logits.push(session.logits(row).unwrap().iter().map(|x| x.to_bits()).collect());
            }
        };
        for tokens in text[..24].chunks(8) {
            step(&mut session, tokens);
        }
        for tokens in text[24..40].chunks(4) {
            step(&mut session, tokens);
        }
        for token in text[40..].chunks(1) {
            step(&mut session, token);
        }
        let stats = session.take_store_stats();
        (logits, session.graph_counts(), stats)
    };
    let (want, launched, _) = run(false);
    let (got, counts, stats) = run(true);
    let pieces: u64 = counts.iter().map(|g| g.pieces).sum();
    let made: u64 = counts.iter().map(|g| g.instantiated).sum();
    eprintln!(
        "  {} device(s): {pieces} pieces as graphs, {made} instances made; {} of {} picks \
         uploaded",
        devices.len(),
        stats.uploads,
        stats.picks
    );
    assert_eq!(launched.iter().map(|g| g.pieces).sum::<u64>(), 0);
    assert!(stats.uploads > 20, "the run was to miss experts: {stats:?}");
    if tensor().is_none() {
        assert!(pieces > 0, "{counts:?}");
        // Each piece's key made one instance for every shape it met, not one a step.
        assert!(made * 4 < pieces, "{counts:?}");
    }
    assert_eq!(got.len(), want.len());
    for (row, (got, want)) in got.iter().zip(&want).enumerate() {
        assert!(got == want, "row {row}: the logits differ with the graphs");
    }
}

/// What a run of a text computes does not depend on what ran before it in the session (#73): on
/// a session where half of every layer's experts have a slot, with every miss uploaded, a text
/// read in steps of eight rows and then a token a step gives the same logits, bit for bit,
/// read first, read again after `Session::restart` in the same slot, and read after another
/// text there (whose experts the tiers then hold instead of its own).
#[test]
fn a_text_after_another_in_the_same_slot_gives_the_same_bits() {
    let Some(devices) = devices() else { return };
    let synthetic = model(31);
    let gguf =
        open("after-another", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let slots = c.experts().used * 8 * layers_per_device(c.n_layer, devices.len());
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.slot_bytes = Some(slots as u64 * shape.slot_bytes().unwrap());
    opts.model.serve = Serve::Stream;
    let mut session = Session::open(&gguf, &c, &w, devices.to_vec(), opts).unwrap();
    let n_expert = c.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).unwrap();
    let texts = [synthetic.shape.tokens(56, 29), synthetic.shape.tokens(56, 30)];
    let mut run = |text: &[u32]| -> Vec<Vec<f32>> {
        session.restart(0).unwrap();
        let mut logits = Vec::new();
        for tokens in text[..40].chunks(8).chain(text[40..].chunks(1)) {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }]).unwrap();
            logits.push(session.logits(0).unwrap().to_vec());
        }
        logits
    };
    let first = run(&texts[0]);
    let again = run(&texts[0]);
    let other = run(&texts[1]);
    let after = run(&texts[0]);
    let stats = session.take_store_stats();
    let differ = |got: &[Vec<f32>]| got.iter().zip(&first).filter(|(g, f)| g != f).count();
    eprintln!(
        "  {} device(s): of {} steps, {} differ read again and {} read after another text; \
         {} of {} picks had no slot",
        devices.len(),
        first.len(),
        differ(&again),
        differ(&after),
        stats.picks - stats.hits,
        stats.picks,
    );
    assert_ne!(other, first, "the two texts differ");
    assert!(stats.picks - stats.hits > 100, "the runs were to miss experts");
    assert_eq!(differ(&again), 0, "the text read again");
    assert_eq!(differ(&after), 0, "the text read after another");
}

/// The routers of the next layers predict the picks of a step of eight rows and the store
/// reads ahead what no tier holds where such reads are picked more often than not: the
/// logits are, to the bit, those of a run with every expert in its slot, with the
/// predictions and without them. (The made-up routers rarely pick what is in no tier, so
/// little is read here; the store's own tests read ahead, and the real file's fingerprint
/// compares with reads ahead.)
#[test]
fn experts_read_ahead_of_their_router_change_nothing() {
    let Some(devices) = devices() else { return };
    let small_ram = |c: &Config, opts: &mut SessionOptions| {
        let per_layer = if tensor().is_some() { devices.len() } else { 1 };
        opts.ram_tier = Some((4 * c.n_layer * per_layer) as u64 * (64 << 10));
    };
    for predict in [0, 1, 2] {
        let (worst, stats) =
            run_with_misses_tuned(&devices, Serve::Stream, &format!("-ahead{predict}"), |c, o| {
                small_ram(c, o);
                o.model.part.predict = predict;
            });
        eprintln!(
            "  predictions of {predict} layers ahead: {} named, {} of them picked; {} read \
             ahead, {} used, {} wasted, {} left; {} demand reads",
            stats.predicted,
            stats.predicted_picked,
            stats.ahead_reads,
            stats.ahead_used,
            stats.ahead_wasted,
            stats.ahead_left,
            stats.demand_reads,
        );
        assert_eq!(worst, 0.0);
        if predict == 0 {
            assert_eq!(stats.predicted, 0);
        } else {
            assert!(stats.predicted > 0 && stats.predicted_picked > 0, "{stats:?}");
        }
    }
}

/// The indexers a probe that asks for them was shown, by layer; every layer reads the
/// reference's input (`inputs`), so that what it shows is held to the reference's own.
struct Shown {
    inputs: Vec<Vec<f32>>,
    indexers: Vec<(usize, IndexerOut)>,
}

impl Probe for Shown {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        Some(self.inputs[layer].clone())
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        if let Some(indexer) = out.indexer {
            self.indexers.push((layer, indexer));
        }
    }

    fn indexer_slot(&self) -> Option<u32> {
        Some(0)
    }
}

/// What a probe that asks for the indexer is shown (#333 measures f16 pooled keys with it): an
/// attention layer's queries and the sequence's pooled keys, from which every row past the
/// dense limit scores its blocks as the reference does, the keys in the pool's format.
/// Measured 2026-12-16 (RTX 4070): 46 rows past the dense limit, their scores 4.5e-7 from the
/// reference's with f32 keys, 5.8e-4 with f16 keys (the rounding).
#[test]
fn the_probe_shows_the_indexers_queries_and_pooled_keys() {
    let Some(devices) = devices() else { return };
    let synthetic = model(11);
    let gguf = open("indexer", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let steps = [8usize, 8, 1, 8, 8, 1];
    let all = synthetic.shape.tokens(steps.iter().sum(), 5);
    let (heads, dim, block) = (c.indexer.n_head, c.indexer.key_dim, c.indexer.block);
    let attention = c.attention_layers.iter().filter(|a| **a).count();
    for keys in [KeyFormat::F32, KeyFormat::F16] {
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::F16);
        opts.model.part.keys = keys;
        let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
        let n_expert = c.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).unwrap();
        let mut state = SequenceState::new(&c);
        let (mut at, mut worst, mut scored, mut half_values) = (0, 0.0f64, 0, true);
        for &count in &steps {
            let tokens = &all[at..at + count];
            let layers = expected(&reference, &c, &w, &state, tokens);
            let inputs = layers.iter().map(|l| l.input.clone()).collect();
            let mut probe = Shown { inputs, indexers: Vec::new() };
            let rows = Rows { slot: 0, tokens, direct: true, wanted: Wanted::None };
            session.step_probed(&[rows], &mut probe).unwrap();
            assert_eq!(probe.indexers.len(), attention, "every attention layer once");
            for (layer, shown) in &probe.indexers {
                assert!(c.attention_layers[*layer]);
                assert_eq!(shown.format, keys);
                assert_eq!(shown.queries.len(), count * heads * dim);
                assert_eq!(shown.keys.len(), (at + count) / block * dim, "the complete blocks");
                half_values &= shown
                    .keys
                    .iter()
                    .all(|v| ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v)) == *v);
                for (row, selection) in layers[*layer].selections.iter().enumerate() {
                    let Some((_, want)) = selection.as_ref().filter(|(_, s)| !s.is_empty()) else {
                        continue;
                    };
                    let u = &shown.queries[row * heads * dim..][..heads * dim];
                    let got: Vec<f32> = shown.keys[..want.len() * dim]
                        .chunks_exact(dim)
                        .map(|key| pieces::block_score(u, key))
                        .collect();
                    worst = worst.max(rel_rms(&got, want));
                    scored += 1;
                }
            }
            let window = reference.window(&state, tokens, LogitRows::None).unwrap();
            reference.commit(&mut state, &window, count).unwrap();
            at += count;
        }
        eprintln!(
            "  keys {keys:?}: {scored} rows past the dense limit, their scores from what the \
             probe shows {worst:.2e} from the reference's"
        );
        assert!(scored >= 4 * attention, "{scored} rows scored");
        assert!(worst < 1e-2, "{worst:.2e}");
        // The keys are the pool's: f16 values exactly when the pool keeps f16.
        assert_eq!(half_values, keys == KeyFormat::F16);
    }
}

/// What every layer of a step gave: the residual after it, the output of its
/// recurrent or attention part, the output of its experts.
#[derive(Default)]
struct Kept {
    layers: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl Probe for Kept {
    fn before(&mut self, _layer: usize) -> Option<Vec<f32>> {
        None
    }

    fn after(&mut self, _layer: usize, out: LayerOut<'_>) {
        self.layers.push((out.residual.to_vec(), out.core.to_vec(), out.ffn.to_vec()));
    }
}

/// Feeds every layer the residual another session had before it and keeps,
/// per row, the largest difference of what the layer gives from what it gave
/// there: of the experts' output, of the core's, of the residual.
struct Fed<'a> {
    /// What the first layer reads, and what the other session's layers gave.
    first: &'a [f32],
    theirs: &'a Kept,
    n: usize,
    wide: usize,
    worst: [f64; 3],
}

impl Probe for Fed<'_> {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        Some(match layer {
            0 => self.first.to_vec(),
            _ => self.theirs.layers[layer - 1].0.clone(),
        })
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        let (residual, core, ffn) = &self.theirs.layers[layer];
        let rows = |ours: &[f32], theirs: &[f32], width: usize| -> f64 {
            ours.chunks(width)
                .zip(theirs.chunks(width))
                .map(|(o, t)| {
                    let error = rel_rms(o, t);
                    // A maximum drops what is not a number.
                    assert!(error.is_finite(), "layer {layer}: a row that is not a number");
                    error
                })
                .fold(0.0, f64::max)
        };
        let errors = [
            rows(out.ffn, ffn, self.n),
            rows(out.core, core, self.n),
            rows(out.residual, residual, self.wide),
        ];
        for (worst, error) in self.worst.iter_mut().zip(errors) {
            *worst = worst.max(error);
        }
    }
}

/// Runs a text on two sessions, one with every expert in its slot and one
/// where half of every layer's experts have a slot and misses are served as
/// `serve` says, each layer of the second reading the residual the first had
/// before that layer. Returns the largest relative RMS difference of a row
/// of a layer between the two: of the experts' output, of the core's output
/// and of the residual after the layer.
fn layers_with_misses<D: GpuDevice + Clone>(devices: &[D], serve: Serve) -> [f64; 3]
where
    D::Gpu: MixtureGpu,
{
    layers_with_misses_of(devices, serve, GgmlType::IQ2_S, GgmlType::Q2_0)
}

/// [`layers_with_misses`] for a model whose experts have gate and up of `gate_ty` and down
/// of `down_ty`.
fn layers_with_misses_of<D: GpuDevice + Clone>(
    devices: &[D],
    serve: Serve,
    gate_ty: GgmlType,
    down_ty: GgmlType,
) -> [f64; 3]
where
    D::Gpu: MixtureGpu,
{
    let synthetic = model_of(31, down_ty);
    let name = format!("fed-{serve:?}-{gate_ty}-{down_ty}");
    let gguf = open(&name, &synthetic.bytes_with_experts(gate_ty, down_ty));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(56, 29);
    let mut whole = session(&gguf, &c, &w, devices.to_vec(), CacheFormat::Q8);

    let slots = c.experts().used * 8;
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty,
        down_ty,
    };
    let layers_per_device = layers_per_device(c.n_layer, devices.len());
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.slot_bytes = Some((slots * layers_per_device) as u64 * shape.slot_bytes().unwrap());
    opts.model.serve = serve;
    // The CPU takes a miss only while its layer has a slot of the RAM tier for it, and uploads
    // the others (`claim_misses` of the store's `hybrid.rs`): the tier holds a step's picks for
    // every layer the store has, two per layer when both devices work on every layer. (The 64
    // MiB of `options` did not for f32 and q2_K with both devices on every layer: 4 of 480
    // misses were uploaded.)
    let store_layers = c.n_layer * if tensor().is_some() { devices.len() } else { 1 };
    let ram = (store_layers * slots) as u64 * shape.slot_bytes().unwrap();
    opts.ram_tier = opts.ram_tier.map(|tier| tier.max(ram));
    let mut missing = Session::open(&gguf, &c, &w, devices.to_vec(), opts).unwrap();
    let n_expert = c.experts().count as u32;
    missing.fill(&mut |_| (0..n_expert).collect()).unwrap();
    missing.take_store_stats();

    let (n, wide) = (c.n_embd, c.wide());
    let mut worst = [0.0f64; 3];
    for tokens in text[..40].chunks(8).chain(text[40..].chunks(1)) {
        let rows = [Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }];
        let mut theirs = Kept::default();
        whole.step_probed(&rows, &mut theirs).unwrap();
        // The first layer reads the embeddings, in every stream.
        let mut first = vec![0.0f32; tokens.len() * wide];
        for (row, &token) in tokens.iter().enumerate() {
            for stream in first[row * wide..(row + 1) * wide].chunks_exact_mut(n) {
                w.token_embd.decode_row(token as usize, stream);
            }
        }
        let mut fed = Fed { first: &first, theirs: &theirs, n, wide, worst };
        missing.step_probed(&rows, &mut fed).unwrap();
        worst = fed.worst;
    }
    let stats = missing.take_store_stats();
    let misses = stats.picks - stats.hits;
    eprintln!(
        "  {gate_ty} and {down_ty}, {} device(s), {serve:?}: {misses} of {} picks had no slot, {} \
         of them computed on the CPU ({} uploads, {} promotions between steps); fed the residuals \
         of a run without \
         misses, a layer's rows differ from that run's by at most {:.2e} (experts), {:.2e} \
         (core), {:.2e} (residual), relative RMS",
        devices.len(),
        stats.picks,
        stats.cpu_experts,
        stats.uploads,
        stats.promotions,
        worst[0],
        worst[1],
        worst[2],
    );
    assert!(misses > 100, "the run was to miss experts: {misses}");
    match serve {
        Serve::Stream => assert_eq!(stats.cpu_experts, 0),
        Serve::Cpu => assert_eq!(stats.cpu_experts, misses),
        Serve::Measured => {}
    }
    worst
}

/// An expert that is in no slot may be computed on the CPU instead, in the
/// kernels' own arithmetic with another order of the float additions: every
/// layer then gives what it gives with every expert in its slot, to the
/// seventh digit (and to a rounding step of one hidden value where a value
/// sits on the boundary between two 8-bit codes).
///
/// The layers are compared one by one, each fed the residual of the run
/// without misses, because two free runs of this model cannot be: its 8-bit
/// activation codes turn a difference in the seventh digit into one in the
/// third within a few layers, and its discrete choices turn that into
/// another answer where two candidates are close. Row 45 of this text is
/// such a place (the two blocks its last attention layer chooses between
/// score 43.09 and 42.95), and of free runs with misses on the CPU one in
/// four gave the other answer there, 0.115 away, as a run with every expert
/// in its slot does when its residual is disturbed by a hundredth. That is
/// the model, not the engine: `experts_uploaded_for_a_step_change_nothing`
/// can compare free runs only because uploads change no bit at all.
#[test]
fn experts_computed_on_the_cpu_change_nothing() {
    let Some(devices) = devices() else { return };
    for serve in [Serve::Cpu, Serve::Measured] {
        let [experts, core, residual] = layers_with_misses(&devices, serve);
        // The core reads the same residual and the same state: no bit differs.
        assert_eq!(core, 0.0, "{serve:?}");
        // An expert left out or added twice is some tenths of a layer's rows.
        assert!(experts < 1e-2, "{serve:?}: experts {experts:.2e}");
        assert!(residual < 1e-2, "{serve:?}: residual {residual:.2e}");
    }
}

/// [`experts_computed_on_the_cpu_change_nothing`] on one Vulkan device (`ARES_TEST_VULKAN`):
/// the host hands a split step the CPU's sums of a layer's misses before its experts run
/// (#214).
#[test]
fn experts_computed_on_the_cpu_change_nothing_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    for serve in [Serve::Cpu, Serve::Measured] {
        let [experts, core, residual] = layers_with_misses(std::slice::from_ref(device), serve);
        assert_eq!(core, 0.0, "{serve:?}");
        assert!(experts < 1e-2, "{serve:?}: experts {experts:.2e}");
        assert!(residual < 1e-2, "{serve:?}: residual {residual:.2e}");
    }
}

/// The misses of a wide step on the CPU (`hybrid/wide.rs` of the store): the experts few
/// rows of a slice of a prompt picked are computed from their RAM slots in the decode
/// steps' arithmetic (8-bit activations) instead of brought through transit and computed in
/// f16 on the device. Every layer, fed the residual of a run with every expert in its slot
/// (in wide steps too), gives what that run gives within the rounding of the 8-bit
/// activations (measured: 1.9e-2 for the experts, 4.5e-3 for the residual, with every miss
/// on the CPU; the many-row kernels' experts are 1.65e-2 from the reference's,
/// `every_layer_of_wide_steps_matches_the_reference`); the core reads the same residual
/// and gives the same bits.
#[test]
fn experts_a_wide_step_misses_computed_on_the_cpu_differ_by_their_rounding() {
    let Some(devices) = devices() else { return };
    wide_misses_on_the_cpu(devices);
}

/// [`experts_a_wide_step_misses_computed_on_the_cpu_differ_by_their_rounding`] on one Vulkan
/// device (`ARES_TEST_VULKAN`).
#[test]
fn experts_a_wide_step_misses_computed_on_the_cpu_differ_by_their_rounding_on_vulkan() {
    let Some(device) = common::gpu::vulkan() else { return };
    wide_misses_on_the_cpu(vec![device.clone()]);
}

fn wide_misses_on_the_cpu<D: GpuDevice + Clone>(devices: Vec<D>)
where
    D::Gpu: MixtureGpu,
{
    let synthetic = model_of(31, GgmlType::Q2_0);
    let (gate_ty, down_ty) = (GgmlType::IQ2_S, GgmlType::Q2_0);
    let gguf = open("fed-wide", &synthetic.bytes_with_experts(gate_ty, down_ty));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(56, 29);
    let wide_rows = |mut opts: SessionOptions| {
        opts.model.part.max_rows = 64;
        opts
    };
    let n_expert = c.experts().count as u32;
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty,
        down_ty,
    };
    let slots = c.experts().used * 8;
    let layers_per_device = layers_per_device(c.n_layer, devices.len());
    for serve in [Serve::Cpu, Serve::Measured] {
        // A run with every expert in its slot, in wide steps too, from the start of the text.
        let mut whole = Session::open(
            &gguf,
            &c,
            &w,
            devices.clone(),
            wide_rows(options(devices.len(), c.n_layer, CacheFormat::Q8)),
        )
        .unwrap();
        whole.fill(&mut |_| (0..n_expert).collect()).unwrap();
        let mut opts = wide_rows(options(devices.len(), c.n_layer, CacheFormat::Q8));
        opts.model.slot_bytes =
            Some((slots * layers_per_device) as u64 * shape.slot_bytes().unwrap());
        opts.model.serve = serve;
        let mut missing = Session::open(&gguf, &c, &w, devices.to_vec(), opts).unwrap();
        missing.fill(&mut |_| (0..n_expert).collect()).unwrap();
        missing.take_store_stats();
        let (n, wide) = (c.n_embd, c.wide());
        let mut worst = [0.0f64; 3];
        // Two wide steps of 25 rows, then one of six (the decode kernels).
        for tokens in text[..50].chunks(25).chain(text[50..].chunks(6)) {
            let rows = [Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }];
            let mut theirs = Kept::default();
            whole.step_probed(&rows, &mut theirs).unwrap();
            let mut first = vec![0.0f32; tokens.len() * wide];
            for (row, &token) in tokens.iter().enumerate() {
                for stream in first[row * wide..(row + 1) * wide].chunks_exact_mut(n) {
                    w.token_embd.decode_row(token as usize, stream);
                }
            }
            let mut fed = Fed { first: &first, theirs: &theirs, n, wide, worst };
            missing.step_probed(&rows, &mut fed).unwrap();
            worst = fed.worst;
        }
        let stats = missing.take_store_stats();
        let wide_stats = missing.take_wide_stats();
        eprintln!(
            "  {} device(s), {serve:?}: {} of {} picks of wide steps had no slot, {} of them \
             computed on the CPU ({} pairs); a layer's rows differ from the run without misses \
             by at most {:.2e} (experts), {:.2e} (core), {:.2e} (residual), relative RMS",
            devices.len(),
            wide_stats.missing,
            wide_stats.picked,
            wide_stats.cpu_experts,
            wide_stats.cpu_pairs,
            worst[0],
            worst[1],
            worst[2],
        );
        assert!(wide_stats.missing > 100, "the wide steps were to miss experts");
        if serve == Serve::Cpu {
            assert!(wide_stats.cpu_experts > 0, "the CPU took the misses it could");
            assert!(stats.cpu_experts >= wide_stats.cpu_experts);
        }
        assert_eq!(worst[1], 0.0, "{serve:?}: the core reads the same residual");
        assert!(worst[0] < 4e-2, "{serve:?}: experts {:.2e}", worst[0]);
        assert!(worst[2] < 2e-2, "{serve:?}: residual {:.2e}", worst[2]);
    }
}

/// Feeds every layer the reference's input and compares what its experts give row by row.
///
/// A row is compared when its experts read what the reference's read and are the
/// reference's: `worst` is the largest relative RMS of such a row's expert output and
/// residual. A row is counted and not compared when the discrete choices before its experts
/// went the other way at a near tie, which the rounding of the products before them can
/// cause (8-bit activations in steps of up to eight rows, f16 operands of the float
/// matrices in wider ones): its router picked another expert, or its attention selected
/// another block, which shows as a core far from the reference's ([`OTHER_BLOCK`]).
struct ExpertRows<'a> {
    expected: &'a [Expected],
    n: usize,
    /// Expert output and residual of the rows that are compared.
    worst: [f64; 2],
    rows: usize,
    compared: usize,
}

/// A row's core is this far from the reference's (relative RMS) only when its attention
/// read other blocks: with the reference's blocks it is within 3e-2
/// (`every_layer_matches_the_reference`), with another block it is another vector.
const OTHER_BLOCK: f64 = 0.1;

impl Probe for ExpertRows<'_> {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        Some(self.expected[layer].input.clone())
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        let want = &self.expected[layer];
        let n = self.n;
        let wide = out.residual.len() / out.picks.len();
        for (row, (got, reference)) in out.picks.iter().zip(&want.picks).enumerate() {
            self.rows += 1;
            let (mut got, mut reference) = (got.clone(), reference.clone());
            got.sort_unstable();
            reference.sort_unstable();
            let at = row * n..(row + 1) * n;
            let streams = row * wide..(row + 1) * wide;
            let errors = [
                rel_rms(&out.core[at.clone()], &want.core[at.clone()]),
                rel_rms(&out.ffn[at.clone()], &want.ffn[at]),
                rel_rms(&out.residual[streams.clone()], &want.output[streams]),
            ];
            // A maximum drops what is not a number.
            assert!(
                errors.iter().all(|e| e.is_finite()),
                "layer {layer}, row {row}: an output that is not a number"
            );
            if got == reference && errors[0] < OTHER_BLOCK {
                self.compared += 1;
                for (worst, error) in self.worst.iter_mut().zip(&errors[1..]) {
                    *worst = worst.max(*error);
                }
            }
        }
    }
}

/// Models with experts of the pairs `part * 7 ..` of [`type_pairs`], in steps of up to eight
/// rows (the decode kernels) and of 64 and 20 rows (the many-row kernels), against the CPU
/// reference of the model.
///
/// First every layer by itself, fed the reference's input, row by row ([`ExpertRows`]):
/// what the experts of a type give is held to the reference there. Then a free run, whose
/// logits are what those differences grow to through the layers of a made-up model (its
/// 8-bit activation codes and its discrete choices amplify them, see
/// `experts_computed_on_the_cpu_change_nothing`): they must be numbers, and the most likely
/// token must be one the reference's logits put near the top.
fn expert_types_match_the_reference(part: usize) {
    let Some(devices) = devices() else { return };
    for (gate_ty, down_ty) in type_pairs().into_iter().skip(7 * part).take(7) {
        check_expert_types(&devices, gate_ty, down_ty, None);
    }
}

/// The kernels a device's probe may choose instead of the first ones (the second shape of gate
/// and up, down in rows), forced on every device, in a model with the down types of the UD
/// files, held to the reference as [`expert_types_match_the_reference`] holds every type.
#[test]
fn the_kernels_a_probe_may_choose_match_the_reference_in_a_model() {
    let Some(devices) = devices() else { return };
    let other =
        ExpertChoice { gate_up_w4: [true; 4], down_rows: [true; 4], ..ExpertChoice::DEFAULT };
    for (gate_ty, down_ty) in [(GgmlType::IQ2_S, GgmlType::Q5_1), (GgmlType::IQ2_S, GgmlType::Q8_0)]
    {
        check_expert_types(&devices, gate_ty, down_ty, Some(other));
    }
}

/// [`expert_types_match_the_reference`] for the model with experts of `gate_ty` and `down_ty`,
/// with the kernels `choice` names on every device when it is given.
fn check_expert_types(
    devices: &[Device],
    gate_ty: GgmlType,
    down_ty: GgmlType,
    choice: Option<ExpertChoice>,
) {
    let synthetic = model_of(41, down_ty);
    let name = format!("types-{gate_ty}-{down_ty}");
    let gguf = open(&name, &synthetic.bytes_with_experts(gate_ty, down_ty));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    if let Some(choice) = choice {
        let shape = ExpertShape {
            n_embd: c.n_embd as u32,
            n_ff: c.experts().ff as u32,
            n_experts: c.experts().count as u32,
            top_k: c.experts().used as u32,
            gate_ty,
            down_ty,
        };
        for device in devices {
            ExpertKernels::assume(device.ordinal(), &shape, choice);
        }
    }
    let reference = Reference::new(&c, &w);
    let steps = [8usize, 3, 64, 20, 1];
    let prompt = synthetic.shape.tokens(steps.iter().sum(), 9);
    let open_session = || {
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
        opts.model.part.max_rows = 64;
        let mut session =
            Session::open(&gguf, &c, &w, devices.to_vec(), opts).expect("the model opens");
        if let Some(choice) = choice {
            for part in session.report() {
                assert!(
                    part.experts.iter().all(|(_, c)| c.gate_up_w4 == choice.gate_up_w4
                        && c.down_rows == choice.down_rows),
                    "the parts run the forced kernels: {:?}",
                    part.experts
                );
            }
        }
        let n_expert = c.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
        session
    };

    // Layer by layer: [up to eight rows, more][expert output, residual] of the rows
    // that are compared.
    let mut session = open_session();
    let mut state = SequenceState::new(&c);
    let mut worst = [[0.0f64; 2]; 2];
    let (mut rows, mut compared, mut at) = (0, 0, 0);
    for count in steps {
        let tokens = &prompt[at..at + count];
        at += count;
        let wide = usize::from(count > 8);
        let layers = expected(&reference, &c, &w, &state, tokens);
        let mut probe =
            ExpertRows { expected: &layers, n: c.n_embd, worst: worst[wide], rows: 0, compared: 0 };
        session
            .step_probed(
                &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                &mut probe,
            )
            .unwrap();
        worst[wide] = probe.worst;
        rows += probe.rows;
        compared += probe.compared;
        let window = reference.window(&state, tokens, LogitRows::None).unwrap();
        reference.commit(&mut state, &window, count).unwrap();
    }
    drop(session);

    // A free run.
    let mut session = open_session();
    let mut state = SequenceState::new(&c);
    let (mut at, mut logits) = (0, [0.0f64; 2]);
    for count in steps {
        let tokens = &prompt[at..at + count];
        at += count;
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])
            .unwrap()
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        let want = window.logits_of(count - 1).unwrap();
        let got = session.logits(0).unwrap();
        let error = rel_rms(got, want);
        // A maximum drops what is not a number.
        assert!(
            error.is_finite() && got.iter().all(|v| v.is_finite()),
            "{gate_ty} and {down_ty}: the logits after {at} tokens are not numbers"
        );
        assert!(
            is_near_best(picks[0], want, error),
            "{gate_ty} and {down_ty}: the most likely token after {at} tokens ({error:.2e})"
        );
        let wide = usize::from(count > 8);
        logits[wide] = logits[wide].max(error);
        reference.commit(&mut state, &window, count).unwrap();
    }
    eprintln!(
        "  ERR {gate_ty} and {down_ty}, {} device(s): the experts of a row differ from the \
         reference's by at most {:.2e} (up to eight rows) and {:.2e} (64 and 20 rows), the \
         residual by {:.2e} and {:.2e}, in the {compared} of {rows} rows of layers that made \
         the reference's choices; the logits of a free run by {:.2e} and {:.2e} (relative \
         RMS)",
        devices.len(),
        worst[0][0],
        worst[1][0],
        worst[0][1],
        worst[1][1],
        logits[0],
        logits[1],
    );
    for (wide, (experts, residual)) in [EXPERT_ROW_8BIT, EXPERT_ROW_F16].iter().enumerate() {
        let what = format!("{gate_ty} and {down_ty}, {}", ["up to eight rows", "wide"][wide]);
        assert!(worst[wide][0] < *experts, "{what}: experts {:.2e}", worst[wide][0]);
        assert!(worst[wide][1] < *residual, "{what}: residual {:.2e}", worst[wide][1]);
    }
    assert!(compared * 100 >= rows * 97, "{compared} of {rows} rows could be compared");
}

/// A float expert with a weight beyond the range of f16 (#76): the many-row kernels hold a
/// float expert's weights as f16, where it would be an infinity. The store finds such an
/// expert when it reads it, steps of up to eight rows compute it as stored (the decode kernels
/// multiply the weights in f32: the most likely tokens are the reference's, up to near ties),
/// a wide step gives it to the CPU's share, which computes it as stored (#166), and without that
/// share a wide step that picks it is refused with an error that names it, where it computed
/// infinities before. Every expert of layer 0 has a down weight of 70144 (BF16 0x4789).
#[test]
fn a_float_expert_beyond_f16_is_computed_as_stored_or_refused_by_name() {
    let Some(devices) = devices() else { return };
    let synthetic = model_of(41, GgmlType::BF16);
    let mut bytes = synthetic.bytes_with_experts(GgmlType::BF16, GgmlType::BF16);
    {
        let gguf = open("beyond-plain", &bytes);
        let c = Config::from_gguf(&gguf).unwrap();
        let info = gguf.tensor("blk.0.ffn_down_exps.weight").expect("layer 0 has experts");
        assert_eq!(info.ty, GgmlType::BF16);
        let per_expert = (info.size as usize) / c.experts().count;
        for expert in 0..c.experts().count {
            let at = info.offset as usize + expert * per_expert;
            bytes[at..at + 2].copy_from_slice(&0x4789u16.to_le_bytes());
        }
    }
    let gguf = open("beyond", &bytes);
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let reference = Reference::new(&c, &w);
    let n_expert = c.experts().count as u32;
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.part.max_rows = 64;
    // The tier in RAM as a load plans it (`Layout::ram_wanted`): a slot for every expert of a
    // float layer in each device's share of it, where the CPU's share reads it (#166). The
    // 64 MiB of the other tests hold a copy of only some of the experts VRAM holds under a
    // tensor split.
    opts.ram_tier = None;
    let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).expect("it opens");
    session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
    {
        let held = session.store();
        let store = &*held;
        let found: Vec<f32> = (0..store.n_layers())
            .flat_map(|at| (0..n_expert).filter_map(move |e| store.beyond_range(at, e)))
            .collect();
        // Layer 0's experts, on the devices that own them.
        assert!(!found.is_empty(), "the store found no expert beyond f16");
        assert!(found.len() <= c.experts().count, "{} experts found", found.len());
        assert!(found.iter().all(|largest| *largest == 70144.0), "{found:?}");
    }
    let prompt = synthetic.shape.tokens(40, 3);
    let mut state = SequenceState::new(&c);
    let mut worst = 0.0f64;
    for tokens in prompt[..24].chunks(8).chain(prompt[24..].chunks(1)) {
        let picks = session
            .step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }])
            .expect("a step of up to eight rows")
            .to_vec();
        let window = reference.window(&state, tokens, LogitRows::All).unwrap();
        let want = window.logits_of(tokens.len() - 1).unwrap();
        let got = session.logits(0).unwrap();
        let error = rel_rms(got, want);
        assert!(error.is_finite() && got.iter().all(|v| v.is_finite()), "logits {error:.2e}");
        assert!(is_near_best(picks[0], want, error), "the most likely token ({error:.2e})");
        worst = worst.max(error);
        reference.commit(&mut state, &window, tokens.len()).unwrap();
    }
    // A wide step gives the expert to the CPU's share, which computes it as stored (#166).
    session.restart(0).unwrap();
    let wide = &prompt[..20];
    let picks = session
        .step(&[Rows { slot: 0, tokens: wide, direct: true, wanted: Wanted::Last }])
        .expect("a wide step with the CPU's share")
        .to_vec();
    let window = reference.window(&SequenceState::new(&c), wide, LogitRows::Last).unwrap();
    let want = window.logits_of(wide.len() - 1).unwrap();
    let got = session.logits(0).unwrap();
    let wide_error = rel_rms(got, want);
    assert!(got.iter().all(|v| v.is_finite()), "a wide step's logits {wide_error:.2e}");
    assert!(is_near_best(picks[0], want, wide_error), "a wide step's token ({wide_error:.2e})");
    let cpu = session.take_store_stats().cpu_experts;
    drop(session);
    // Without the CPU's share (every miss streamed) nothing computes it as stored in a wide
    // step: refused by name.
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.part.max_rows = 64;
    opts.model.serve = Serve::Stream;
    let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).expect("it opens");
    session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
    let refused =
        session.step(&[Rows { slot: 0, tokens: wide, direct: true, wanted: Wanted::Last }]);
    let error = refused.expect_err("a wide step without the CPU's share is refused").to_string();
    eprintln!(
        "  BEYOND {} device(s): the logits of steps of up to eight rows differ from the \
         reference's by at most {worst:.2e} (relative RMS), of a wide step with the CPU's share \
         by {wide_error:.2e} ({cpu} experts on the CPU); without the share: {error}",
        devices.len()
    );
    assert!(cpu > 0, "the CPU computed none of the wide step's experts");
    assert!(error.contains("of layer 0") && error.contains("beyond the range of f16"), "{error}");
}

/// The matrices the device multiplies unquantized (the stream mixers' down, up and inject,
/// the n-gram block's key and value) in every weight type, each layer of steps of up to eight
/// rows (the fused read and the exact decode kernel) and of a wide step (the type's tile
/// kernel) fed the reference's input, where the reference decodes the same weights. The rank
/// of the mixers is 256 and every row width a multiple of 256, so that every type can hold
/// them; the n-gram table takes the type too where it can hold rows of 32 values (the 32-value
/// types the writer encodes), else IQ4_NL. (The kernels themselves give the bits of the
/// decoded weights in F32: `crates/cuda/tests/{mmvq,q4}.rs`.)
///
/// Each type is a model of its own, and the bounds are those of a model's numbers: on
/// 2026-11-17 (one card, the 28 types) the recurrent cores differed by 3.6e-4 to 2.3e-3, the
/// residuals by at most 2.4e-2, and the experts by up to 0.21 (IQ1_S: a row whose picks flip
/// at a near tie, as the experts take 8-bit inputs); an attention core of a wide step
/// differed by 0.22 in one model (Q1_0), where a row past the dense limit selected another
/// block than the reference at a near tie of the indexer's scores (f16 keys on the device),
/// with its residual within the bound. The experts are held to the bound of a wide step of
/// quantized dense matrices (0.3). All types are run and printed before a bound is checked.
fn float_path_types_match_the_reference(part: usize) {
    let Some(devices) = devices() else { return };
    let types: Vec<GgmlType> = ExpertShape::types().collect();
    let table_types = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
    ];
    let mut failed = Vec::new();
    for ty in types.into_iter().skip(7 * part).take(7) {
        let mut synthetic = model(23);
        synthetic.shape.mixer_rank = 256;
        synthetic.lazy_type = Some(if table_types.contains(&ty) { ty } else { GgmlType::IQ4_NL });
        let gguf = open(
            &format!("float-path-{}", ty.name()),
            &synthetic.bytes_with_types(Some((GgmlType::IQ2_S, GgmlType::Q2_0)), ty),
        );
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        assert_eq!(w.layers[0].attn_mixer.down.ty(), ty);
        let reference = Reference::new(&c, &w);
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
        opts.model.part.max_rows = 64;
        let mut session =
            Session::open(&gguf, &c, &w, devices.clone(), opts).expect("the model opens");
        let n_expert = c.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).expect("the tiers fill");
        let steps = [8usize, 5, 1, 17, 3];
        let all = synthetic.shape.tokens(steps.iter().sum(), 3);
        let mut state = SequenceState::new(&c);
        // Per kind of step (up to eight rows, wide), per kind of layer.
        let mut worst = [[[0.0f64; 3]; 2]; 2];
        let (mut rows, mut same_picks, mut at) = (0, 0, 0);
        for &count in &steps {
            let tokens = &all[at..at + count];
            let wide = usize::from(count > 8);
            let layers = expected(&reference, &c, &w, &state, tokens);
            let mut probe = Compare::new(&layers, &c, worst[wide]);
            session
                .step_probed(
                    &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                    &mut probe,
                )
                .unwrap();
            worst[wide] = probe.worst;
            rows += probe.rows;
            same_picks += probe.same_picks;
            let window = reference.window(&state, tokens, LogitRows::None).unwrap();
            reference.commit(&mut state, &window, count).unwrap();
            at += count;
        }
        for (wide, worst) in worst.iter().enumerate() {
            let what = format!("{ty}, {}", ["up to eight rows", "wide"][wide]);
            eprintln!(
                "  ERR {what}, {} device(s): recurrent layers: core {:.2e}, experts {:.2e}, \
                 residual {:.2e}; attention layers: core {:.2e}, experts {:.2e}, residual {:.2e}",
                devices.len(),
                worst[0][0],
                worst[0][1],
                worst[0][2],
                worst[1][0],
                worst[1][1],
                worst[1][2],
            );
            let mut check = |ok: bool, text: String| {
                if !ok {
                    failed.push(format!("{what}: {text}"));
                }
            };
            check(worst[0][0] < 5e-3, format!("recurrent core {:.2e}", worst[0][0]));
            check(worst[1][0] < 0.3, format!("attention core {:.2e}", worst[1][0]));
            for kind in worst {
                check(kind[1] < 0.3, format!("experts {:.2e}", kind[1]));
                check(kind[2] < 4e-2, format!("residual {:.2e}", kind[2]));
            }
        }
        if same_picks * 100 < rows * 95 {
            failed.push(format!("{ty}: {same_picks} of {rows} routings"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn float_path_matrices_of_every_weight_type_match_the_reference_1() {
    float_path_types_match_the_reference(0);
}

#[test]
fn float_path_matrices_of_every_weight_type_match_the_reference_2() {
    float_path_types_match_the_reference(1);
}

#[test]
fn float_path_matrices_of_every_weight_type_match_the_reference_3() {
    float_path_types_match_the_reference(2);
}

#[test]
fn float_path_matrices_of_every_weight_type_match_the_reference_4() {
    float_path_types_match_the_reference(3);
}

/// The bounds of one row's expert output and of its residual against the reference's
/// (relative RMS). In steps of up to eight rows the decode kernels round the activations and
/// the hidden values to 8 bits: 1.4e-2 to 2.8e-2 and 3.4e-3 to 6.0e-3 over the 28 pairs of
/// types, on one card and on two (2026-11-12). In wider steps the many-row kernels round
/// both to f16 and the dense products before them read f16 operands: 5.9e-3 to 1.3e-2 and
/// 2.3e-3 to 3.6e-3. 764 to 768 of a model's 768 rows of layers were compared.
const EXPERT_ROW_8BIT: (f64, f64) = (8e-2, 2e-2);
const EXPERT_ROW_F16: (f64, f64) = (4e-2, 1e-2);

#[test]
fn experts_of_every_weight_type_match_the_reference_1() {
    expert_types_match_the_reference(0);
}

#[test]
fn experts_of_every_weight_type_match_the_reference_2() {
    expert_types_match_the_reference(1);
}

#[test]
fn experts_of_every_weight_type_match_the_reference_3() {
    expert_types_match_the_reference(2);
}

#[test]
fn experts_of_every_weight_type_match_the_reference_4() {
    expert_types_match_the_reference(3);
}

/// An expert of any weight type that is in no slot is computed on the CPU with the result
/// the device gives, within the bound of the types of the real file
/// (`experts_computed_on_the_cpu_change_nothing`).
fn expert_types_on_the_cpu_change_nothing(part: usize) {
    let Some(devices) = devices() else { return };
    for (gate_ty, down_ty) in type_pairs().into_iter().skip(7 * part).take(7) {
        let [experts, core, residual] =
            layers_with_misses_of(&devices, Serve::Cpu, gate_ty, down_ty);
        assert_eq!(core, 0.0, "{gate_ty} and {down_ty}");
        assert!(experts < 1e-2, "{gate_ty} and {down_ty}: experts {experts:.2e}");
        assert!(residual < 1e-2, "{gate_ty} and {down_ty}: residual {residual:.2e}");
    }
}

#[test]
fn experts_of_every_weight_type_on_the_cpu_change_nothing_1() {
    expert_types_on_the_cpu_change_nothing(0);
}

#[test]
fn experts_of_every_weight_type_on_the_cpu_change_nothing_2() {
    expert_types_on_the_cpu_change_nothing(1);
}

#[test]
fn experts_of_every_weight_type_on_the_cpu_change_nothing_3() {
    expert_types_on_the_cpu_change_nothing(2);
}

#[test]
fn experts_of_every_weight_type_on_the_cpu_change_nothing_4() {
    expert_types_on_the_cpu_change_nothing(3);
}

/// The profile adds up the device time of timed steps by kind, and steps
/// run on while it is paused.
#[test]
fn the_profile_times_steps_by_kind() {
    let Some(devices) = devices() else { return };
    let synthetic = model(41);
    let gguf = open("profile", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let profile = Arc::new(Profile::new());
    let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
    opts.model.part.profile = Some(profile.clone());
    // With experts outside their slots: a kernel that waits for the host
    // while the host records timed events.
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let slots = (c.experts().used * 8 * layers_per_device(c.n_layer, devices.len())) as u64;
    opts.model.slot_bytes = Some(slots * shape.slot_bytes().unwrap());
    let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
    let n_expert = c.experts().count as u32;
    session.fill(&mut |_| (0..n_expert).collect()).unwrap();
    let text = synthetic.shape.tokens(32, 2);
    let rows = |tokens| Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last };
    profile.pause(true);
    session.step(&[rows(&text[..8])]).unwrap();
    assert!(profile.totals().is_empty(), "a paused profile counts nothing");
    profile.pause(false);
    for token in text[8..].chunks(1) {
        session.step(&[rows(token)]).unwrap();
    }
    let totals = profile.totals();
    assert_eq!(totals.len(), devices.len());
    for (device, (steps, ms)) in totals.iter().enumerate() {
        assert_eq!(*steps, 24);
        let per_step: Vec<String> =
            PHASES.iter().map(|p| format!("{p:?} {:.3}", ms[*p as usize] / 24.0)).collect();
        eprintln!("  device {device}: ms per step: {}", per_step.join(", "));
        assert!(ms.iter().all(|ms| ms.is_finite() && *ms >= 0.0));
        // A worker has no mixers: it exchanges with the device that has.
        let mixes = ms[Phase::Mixers as usize] > 0.0;
        let works = tensor().is_some() && ms[Phase::Exchange as usize] > 0.0;
        assert!(ms[Phase::Experts as usize] > 0.0 && (mixes || works));
    }
}

/// A step of many layers is not enqueued to its end while the device waits
/// for an expert: the driver's queue of commands is finite, and a host that
/// fills it can no longer bring the expert. 48 layers are about 1 300
/// launches a step, as in the real model.
#[test]
fn a_long_step_that_misses_experts_ends() {
    let Some(devices) = devices() else { return };
    let mut synthetic = model(47);
    synthetic.shape.n_layer = 48;
    let gguf = open("long", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: c.experts().count as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let slots = (c.experts().used * 8 * layers_per_device(c.n_layer, devices.len())) as u64;
    let text = synthetic.shape.tokens(96, 3);
    for serve in [Serve::Stream, Serve::Measured] {
        let mut opts = options(devices.len(), c.n_layer, CacheFormat::Q8);
        opts.model.slot_bytes = Some(slots * shape.slot_bytes().unwrap());
        opts.model.serve = serve;
        opts.model.stall = std::time::Duration::from_secs(20);
        let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
        let n_expert = c.experts().count as u32;
        session.fill(&mut |_| (0..n_expert).collect()).unwrap();
        session.take_store_stats();
        for tokens in text.chunks(8) {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::Last }]).unwrap();
        }
        let stats = session.take_store_stats();
        let misses = stats.picks - stats.hits;
        eprintln!(
            "  {} device(s), {serve:?}: 12 steps of 8 rows through 48 layers, {misses} of {} picks \
             without a slot",
            devices.len(),
            stats.picks
        );
        assert!(misses > 500, "the run was to miss experts: {misses}");
    }
}

/// The routers' pruning (`device/prune.rs`): with every expert in a tier it
/// touches nothing, and the logits are those of a session without it, bit for
/// bit; with most experts only in the file, each rule leaves out or stands in
/// for what the file alone holds, so that no step waits for a read, and every
/// logit stays a number.
#[test]
fn pruning_touches_only_what_the_file_alone_holds() {
    let Some(devices) = devices() else { return };
    let mut synthetic = model(53);
    synthetic.shape.n_expert = if tensor().is_some() { 384 } else { 192 };
    let gguf = open("prune", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(48, 17);
    let run = |session: &mut Session<'_>| -> Vec<Vec<f32>> {
        let mut logits = Vec::new();
        for tokens in text[..16].chunks(8) {
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::All }]).unwrap();
            logits.extend((0..tokens.len()).map(|row| session.logits(row).unwrap().to_vec()));
        }
        for token in text[16..].chunks(1) {
            session
                .step(&[Rows { slot: 0, tokens: token, direct: true, wanted: Wanted::Last }])
                .unwrap();
            logits.push(session.logits(0).unwrap().to_vec());
        }
        logits
    };
    let n_expert = c.experts().count;
    // Each expert's most similar ones: its next numbers, nearer first.
    let key = ProfileKey::new(b"made-up model", c.n_layer as u32, n_expert as u32);
    let mut near = ExpertNeighbours::new(key, 4);
    for layer in 0..c.n_layer {
        for expert in 0..n_expert {
            for (i, entry) in near.of_mut(layer, expert).iter_mut().enumerate() {
                let other = (expert + 1 + 7 * i) % n_expert;
                *entry = Near { expert: other as u16, closeness: 0.9 - 0.1 * i as f32, scale: 1.0 };
            }
        }
    }
    let near = Arc::new(near);
    let setup = |rule: PruneRule, weights: PruneWeights| PruneSetup {
        prune: Prune { weights, ..Prune::new(rule, 0) },
        near: Some(near.clone()),
    };
    let base = options(devices.len(), c.n_layer, CacheFormat::Q8);

    // Every expert in VRAM: nothing to prune.
    let want = run(&mut session(&gguf, &c, &w, devices.clone(), CacheFormat::Q8));
    let mut opts = base.clone();
    opts.model.part.prune = Some(setup(PruneRule::Skip, PruneWeights::Keep));
    let mut pruned = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
    pruned.fill(&mut |_| (0..n_expert as u32).collect()).unwrap();
    pruned.take_prune_stats();
    let got = run(&mut pruned);
    assert_eq!(got, want, "pruning touched a pick whose expert has a slot");
    let stats = pruned.take_prune_stats();
    assert!(stats.picks > 0);
    assert_eq!(stats.touched + stats.stood_in, 0);
    drop(pruned);

    // A slot per pick a step can need in VRAM, as few in RAM: most experts
    // are only in the file.
    let shape = ExpertShape {
        n_embd: c.n_embd as u32,
        n_ff: c.experts().ff as u32,
        n_experts: n_expert as u32,
        top_k: c.experts().used as u32,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
    };
    let per_layer = c.experts().used * 8;
    let slots = (per_layer * layers_per_device(c.n_layer, devices.len())) as u64;
    for (rule, weights) in [
        (PruneRule::Skip, PruneWeights::Keep),
        (PruneRule::Skip, PruneWeights::Renormalise),
        (PruneRule::Router, PruneWeights::Renormalise),
        (PruneRule::Similar, PruneWeights::Keep),
        (PruneRule::Similar, PruneWeights::Scaled),
    ] {
        let mut opts = base.clone();
        opts.model.part.prune = Some(setup(rule, weights));
        opts.model.slot_bytes = Some(slots * shape.slot_bytes().unwrap());
        opts.model.serve = Serve::Stream;
        opts.ram_tier = Some(slots * shape.slot_bytes().unwrap() * 2);
        let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
        session.fill(&mut |_| (0..n_expert as u32).collect()).unwrap();
        session.take_store_stats();
        session.take_prune_stats();
        let got = run(&mut session);
        let store = session.take_store_stats();
        let pruned = session.take_prune_stats();
        eprintln!(
            "  {} device(s), {rule:?} with {weights:?} weights: {} picks, {} left out, {} stood \
             in for; {} in a slot, {} from RAM, {} from the file",
            devices.len(),
            pruned.picks,
            pruned.left_out(),
            pruned.stood_in,
            store.hits,
            store.miss_from_ram,
            store.miss_from_disk,
        );
        assert!(got.iter().flatten().all(|v| v.is_finite()), "{rule:?}: a logit that is no number");
        assert!(pruned.touched > 0, "{rule:?} touched nothing");
        match rule {
            // Every pick only the file holds is left out or stood in for.
            PruneRule::Skip | PruneRule::Router => assert_eq!(store.miss_from_disk, 0),
            // A pick none of whose similar experts is in a tier stays.
            PruneRule::Similar => assert!(pruned.stood_in > 0),
        }
        if rule != PruneRule::Skip {
            assert_eq!(pruned.left_out(), 0, "{rule:?} left a pick out");
        }
    }
}

/// Every layer of a real model (`ARES_TEST_QWEN4_35B`, `ARES_TEST_FLASH_NEXT`: the first part
/// of the file), each fed the reference's input, against the reference: the prompt of a
/// question in steps of eight rows (the decode kernels), of one row, and in one wide step,
/// with every expert that has no slot uploaded (`Serve::Stream`: the device's arithmetic
/// alone), and the logits of the prompt's last row. Prints, per kind of layer, the largest
/// relative RMS difference, the layers whose residual is off by more than
/// `ARES_TEST_LAYER_REPORT` (default 0.05), and how many rows of layers picked other experts
/// than the reference.
///
/// Measured 2026-12-06 on the RTX 4070 (Qwen4-35B-A3B UD-Q4_K_XL; Flash-Next Swift IQ2_XS),
/// steps of eight rows: recurrent core 1.5e-2 (1.3e-2), attention core 2.7e-2 (3.4e-2), the
/// experts of rows with the reference's picks 2.0e-2 (2.2e-2), 94 % (93 %) of the rows of a
/// layer with the reference's experts, the last row's logits 9.2e-3 (1.4e-2) off; a wide step
/// and steps of one row alike. The bounds are these with room. With `ARES_TEST_LAYER_CHAIN=1`
/// every layer reads the device's own residual and nothing is asserted: the differences add up
/// as in a run (after the last layer 21 % for the 35B in steps of eight rows, 12 % in a wide
/// step; Flash-Next 6.5 % and 2.5 %). With `ARES_TEST_REFERENCE_ROUNDED=1` the reference rounds
/// the activations of its quantized products and its keys and values as the decode kernels and
/// the `q8` cache do (#183; 2026-12-15, the 35B in steps of eight rows: recurrent core 1.6e-3,
/// attention core 7.8e-3, experts 1.3e-2, 1354 of 1360 rows with the reference's experts);
/// `ARES_TEST_KV=f16` keeps K and V in f16 on the device and in the reference.
#[test]
fn every_layer_of_a_real_model_against_the_reference() {
    let Some(devices) = devices() else { return };
    let report: f64 =
        std::env::var("ARES_TEST_LAYER_REPORT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05);
    for variable in ["ARES_TEST_QWEN4_35B", "ARES_TEST_FLASH_NEXT"] {
        let Some(path) = std::env::var_os(variable) else {
            eprintln!("skipped: set {variable} to the first part of the model's file");
            continue;
        };
        let gguf = Gguf::open(&path).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        let w = Weights::load(&gguf, &c).unwrap();
        // `ARES_TEST_REFERENCE_ROUNDED=1` holds the device to a reference that rounds the
        // activations of every quantized product as the integer weight kernels do (#183): what
        // is left in steps of eight rows is the device's error beyond that rounding.
        // (With `ARES_TEST_KV=f16` the reference keeps its keys and values as they are.)
        let rounded = std::env::var("ARES_TEST_REFERENCE_ROUNDED").is_ok_and(|v| v == "1");
        let f16_kv = std::env::var("ARES_TEST_KV").is_ok_and(|v| v == "f16");
        let parts: Vec<_> = ares_model::qwen4exp::RoundedPart::ALL
            .into_iter()
            .filter(|part| {
                rounded && !(f16_kv && *part == ares_model::qwen4exp::RoundedPart::Cache)
            })
            .collect();
        let reference = Reference::new(&c, &w).round_activations(&parts);
        let tokenizer = ares_tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
        let options = ares_tokenizer::ChatOptions {
            add_generation_prompt: true,
            enable_thinking: false,
            ..ares_tokenizer::ChatOptions::default()
        };
        let message =
            ares_tokenizer::Message::new("user", "Explain in three sentences why the sky is blue.");
        let text = tokenizer.render_chat(&[message], &[], &options).unwrap();
        let prompt = tokenizer
            .encode(text, ares_tokenizer::EncodeOptions { add_special: true, parse_special: true });
        let n = prompt.len();
        let shapes: [(&str, Vec<usize>); 3] = [
            ("steps of eight rows", (0..n).step_by(8).map(|at| (n - at).min(8)).collect()),
            ("steps of one row", vec![1; n]),
            ("one wide step", vec![n]),
        ];
        // `ARES_TEST_LAYER_STEPS` (`eight`, `one`, `wide`, separated by commas) runs fewer;
        // `ARES_TEST_LAYER_CHAIN=1` lets every layer read the device's residual, so that the
        // differences add up as in a run.
        let asked = std::env::var("ARES_TEST_LAYER_STEPS").unwrap_or_default();
        let chain = std::env::var("ARES_TEST_LAYER_CHAIN").is_ok_and(|v| v == "1");
        for (name, steps) in shapes {
            if !asked.is_empty() && !asked.split(',').any(|word| name.contains(word)) {
                continue;
            }
            let mut opts = options_of_real(devices.len(), c.n_layer);
            opts.model.serve = Serve::Stream;
            let mut session = Session::open(&gguf, &c, &w, devices.clone(), opts).unwrap();
            session.fill(&mut |_| Vec::new()).unwrap();
            let mut state = SequenceState::new(&c);
            let mut worst = [[0.0f64; 3]; 2];
            let mut at_layer = [[0usize; 3]; 2];
            let mut same_picks_experts = [0.0f64; 2];
            let (mut rows, mut same_picks, mut flipped) = (0, 0, 0);
            let mut at = 0;
            let mut logits = (Vec::new(), Vec::new());
            for (i, &count) in steps.iter().enumerate() {
                let tokens = &prompt[at..at + count];
                let layers = expected(&reference, &c, &w, &state, tokens);
                let last = i + 1 == steps.len();
                let wanted = if last { Wanted::Last } else { Wanted::None };
                let mut probe = Compare::new(&layers, &c, [[0.0; 3]; 2]);
                let mut by_layer = PerLayer {
                    inner: &mut probe,
                    residual: Vec::new(),
                    same_picks_experts: [0.0; 2],
                    chain,
                };
                session
                    .step_probed(&[Rows { slot: 0, tokens, direct: true, wanted }], &mut by_layer)
                    .unwrap();
                for (worst, step) in same_picks_experts.iter_mut().zip(by_layer.same_picks_experts)
                {
                    *worst = worst.max(step);
                }
                for (layer, error) in by_layer.residual {
                    if error > report || (chain && last && layer + 1 == c.n_layer) {
                        eprintln!("    {name}: step {i} layer {layer}: residual {error:.3e}");
                    }
                }
                for kind in 0..2 {
                    for part in 0..3 {
                        if probe.worst[kind][part] > worst[kind][part] {
                            worst[kind][part] = probe.worst[kind][part];
                            at_layer[kind][part] = i;
                        }
                    }
                }
                rows += probe.rows;
                same_picks += probe.same_picks;
                flipped += probe.flipped;
                let window = reference
                    .window(&state, tokens, if last { LogitRows::Last } else { LogitRows::None })
                    .unwrap();
                if last {
                    logits = (
                        session.logits(0).unwrap().to_vec(),
                        window.logits_of(count - 1).unwrap().to_vec(),
                    );
                }
                reference.commit(&mut state, &window, count).unwrap();
                at += count;
            }
            let (got, want) = logits;
            eprintln!(
                "  {variable}, {} device(s), {name}: recurrent layers: core {:.2e}, experts \
                 {:.2e}, residual {:.2e}; attention layers: core {:.2e}, experts {:.2e}, \
                 residual {:.2e} (the worst in steps {at_layer:?}); experts of rows with the \
                 reference's picks {:.2e} and {:.2e}; {same_picks} of {rows} rows \
                 of layers with the reference's experts, {flipped} attention rows read other \
                 blocks at a near tie; the last row's logits {:.2e} off, its token {} against \
                 the reference's {}",
                devices.len(),
                worst[0][0],
                worst[0][1],
                worst[0][2],
                worst[1][0],
                worst[1][1],
                worst[1][2],
                same_picks_experts[0],
                same_picks_experts[1],
                rel_rms(&got, &want),
                arg_max(&got),
                arg_max(&want),
            );
            assert!(got.iter().all(|v| v.is_finite()));
            if chain {
                continue;
            }
            assert!(worst[0][0] < 3e-2 && worst[1][0] < 5e-2, "{variable}, {name}: the cores");
            assert!(
                same_picks_experts.iter().all(|e| *e < 4e-2),
                "{variable}, {name}: the experts {same_picks_experts:?}"
            );
            assert!(same_picks * 10 >= rows * 9, "{variable}, {name}: {same_picks} of {rows}");
            let error = rel_rms(&got, &want);
            assert!(error < 3e-2, "{variable}, {name}: the logits {error:.2e}");
            assert!(is_near_best(arg_max(&got), &want, error), "{variable}, {name}: the token");
        }
    }
}

/// The options of a real model on `devices` devices: the slots its sizes give, a RAM tier of
/// 2 GiB, and the misses from the file.
fn options_of_real(devices: usize, n_layer: usize) -> SessionOptions {
    // `ARES_TEST_KV=f16` keeps K and V in f16 instead of q8 (#183: what the cache's rounding
    // adds to the attention layers).
    let kv = match std::env::var("ARES_TEST_KV").as_deref() {
        Ok("f16") => CacheFormat::F16,
        _ => CacheFormat::Q8,
    };
    let mut opts = options(devices, n_layer, kv);
    opts.model.reserve = None;
    opts.model.cpu_workers = None;
    opts.model.part.max_rows = 256;
    opts.ram_tier = Some(2 << 30);
    opts
}

/// [`Compare`] that keeps each layer's residual difference too, and the largest difference of
/// the experts' output of a row whose picks are the reference's, by kind of layer.
struct PerLayer<'p, 'a> {
    inner: &'p mut Compare<'a>,
    residual: Vec<(usize, f64)>,
    same_picks_experts: [f64; 2],
    /// Whether the layers read the device's residual instead of the reference's.
    chain: bool,
}

impl Probe for PerLayer<'_, '_> {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        // A chain keeps the device's own residual: the differences add up over the layers.
        self.inner.before(layer).filter(|_| !self.chain)
    }

    fn after(&mut self, layer: usize, out: LayerOut<'_>) {
        let want = &self.inner.expected[layer];
        self.residual.push((layer, rel_rms(out.residual, &want.output)));
        let n = out.ffn.len() / out.picks.len().max(1);
        let kind = usize::from(self.inner.attention[layer]);
        for (row, (got, picks)) in out.picks.iter().zip(&want.picks).enumerate() {
            if got == picks {
                let at = row * n..(row + 1) * n;
                let error = rel_rms(&out.ffn[at.clone()], &want.ffn[at]);
                self.same_picks_experts[kind] = self.same_picks_experts[kind].max(error);
            }
        }
        self.inner.after(layer, out);
    }
}

/// Keeps what every attention layer gave the rows of a step, and the residual every layer left;
/// fed with `inputs`, it gives every layer those inputs (the residual after the layer before)
/// in place of its own.
#[derive(Default)]
struct Rows75 {
    inputs: Option<Vec<Vec<f32>>>,
    residuals: Vec<Vec<f32>>,
    cores: Vec<Vec<f32>>,
}

impl Probe for Rows75 {
    fn before(&mut self, layer: usize) -> Option<Vec<f32>> {
        let inputs = self.inputs.as_ref()?;
        (layer > 0).then(|| inputs[layer - 1].clone())
    }

    fn after(&mut self, _layer: usize, out: LayerOut<'_>) {
        self.residuals.push(out.residual.to_vec());
        self.cores.push(out.core.to_vec());
    }
}

/// A draft window's rows past the indexer's dense limit read a tile that leaves the newest cells
/// inside the window as the same rows read it in steps of their own (#75): converted from its
/// leaving point on. With K and V in `q5` (128 newest cells exact) tile 1 leaves at cell 384;
/// the rows 380 to 387 run once one a step and once as a window of eight, every layer fed the
/// same input, after the same prompt: the attention layers give the window's rows what they give
/// the rows alone. Before the fix the window's rows from 384 on read the tile's exact entry.
#[test]
fn a_window_reads_a_tile_that_leaves_inside_it_as_its_rows_alone_do() {
    let Some(devices) = devices() else { return };
    let synthetic = model(19);
    let gguf = open("leaving", &synthetic.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let text = synthetic.shape.tokens(388, 21);
    let prompt = |session: &mut Session<'_>| {
        for at in (0..380).step_by(8) {
            let tokens = &text[at..(at + 8).min(380)];
            session.step(&[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }]).unwrap();
        }
    };
    let n = c.n_layer;
    // One row a step: each layer's input (the residual of the layer before) and core output.
    let mut alone = session(&gguf, &c, &w, devices.clone(), CacheFormat::Q5);
    prompt(&mut alone);
    let (mut inputs, mut cores) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for at in 380..388 {
        let mut probe = Rows75::default();
        let tokens = &text[at..at + 1];
        alone
            .step_probed(
                &[Rows { slot: 0, tokens, direct: true, wanted: Wanted::None }],
                &mut probe,
            )
            .unwrap();
        for layer in 0..n {
            inputs[layer].extend_from_slice(&probe.residuals[layer]);
            cores[layer].extend_from_slice(&probe.cores[layer]);
        }
    }
    drop(alone);
    // The same rows as a window, each layer fed the inputs of the rows alone.
    let mut windowed = session(&gguf, &c, &w, devices.clone(), CacheFormat::Q5);
    prompt(&mut windowed);
    let mut probe = Rows75 { inputs: Some(inputs), ..Rows75::default() };
    let tokens = &text[380..388];
    windowed
        .step_probed(&[Rows { slot: 0, tokens, direct: false, wanted: Wanted::None }], &mut probe)
        .unwrap();
    let width = c.n_embd;
    let mut worst = [0.0f64; 2];
    for layer in (0..n).filter(|l| c.is_attention(*l)) {
        for row in 0..8 {
            let got = &probe.cores[layer][row * width..(row + 1) * width];
            let want = &cores[layer][row * width..(row + 1) * width];
            let past = usize::from(380 + row >= 384);
            worst[past] = worst[past].max(rel_rms(got, want));
        }
    }
    eprintln!(
        "  {} device(s): attention of a window's rows against the rows alone: before the leaving \
         point {:.2e}, from it on {:.2e} (relative RMS)",
        devices.len(),
        worst[0],
        worst[1]
    );
    // A row of a window reads the same cells in the same form as alone, with the same pieces:
    // the same bits (0 on the RTX 4070 and 4.0e-2 from the leaving point on before the fix).
    assert!(worst[0] < 1e-3, "before the leaving point {:.2e}", worst[0]);
    assert!(worst[1] < 1e-3, "from the leaving point on {:.2e}", worst[1]);
}
