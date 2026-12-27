//! What the DFlash drafter costs on a device, phase by phase: the inject of a step of `R` rows
//! (the taps' fusion and every layer's keys and values into the ring), the pass (the layers),
//! the model's draft head over the pass's rows and the selection (the best candidates, the
//! selector's gate and the walk). The drafter is the file's, the head the model file's
//! `output.weight` (its first `--head-rows` rows), the taps and embedding rows random. The ring
//! is filled to `--depth` positions first, so the attention reads a full window at depth.
//!
//! ```text
//! dflash_bench --drafter FILE --model FILE [--backend cuda|vulkan] [--device N|NAME]
//!     [--head-rows N] [--depth 4096] [--iters 50] [--rows 1,8,16] [--products-only]
//! ```
//!
//! `--products-only` times the drafter's weight products alone, in the order and with the rows
//! of the inject and the pass, through the backend's own `Kernels` (no DFlash kernels): on a
//! backend without the drafter's kernels it says what its products will cost.
//!
//! Every phase is timed with the device's timed events around it, alone on the stream, and
//! the median of `--iters` runs is printed in microseconds.

use std::path::PathBuf;

use ares_core::{GgmlType, Ledger};
use ares_gguf::Gguf;
use ares_gpu::{
    Cuda, DeviceBuffer as _, DevicePtr, Event as _, Gpu, GpuDevice, Kernels as _, MAX_BATCH,
    PrefillPath, Stream as _, Vulkan, WeightRange,
};
use ares_model::dflash::{Config, Drafter, DrafterSetup, PassSeq, Weights};

struct Args {
    drafter: PathBuf,
    model: PathBuf,
    backend: String,
    device: String,
    head_rows: Option<u32>,
    depth: u32,
    iters: usize,
    rows: Vec<u32>,
    products_only: bool,
}

fn args() -> Args {
    let mut a = Args {
        drafter: PathBuf::new(),
        model: PathBuf::new(),
        backend: "cuda".into(),
        device: "0".into(),
        head_rows: None,
        depth: 4096,
        iters: 50,
        rows: vec![1, 8, 16],
        products_only: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} takes a value"));
        match flag.as_str() {
            "--drafter" => a.drafter = value().into(),
            "--model" => a.model = value().into(),
            "--backend" => a.backend = value(),
            "--device" => a.device = value(),
            "--head-rows" => a.head_rows = Some(value().parse().expect("--head-rows N")),
            "--depth" => a.depth = value().parse().expect("--depth N"),
            "--iters" => a.iters = value().parse().expect("--iters N"),
            "--rows" => {
                a.rows = value().split(',').map(|v| v.parse().expect("--rows 1,8")).collect()
            }
            "--products-only" => a.products_only = true,
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

/// Normal-ish numbers from a seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / 8_388_608.0 - 1.0) * 1.7
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Work that keeps the device busy while the host queues a timed phase: products of the head,
/// so that the phase's kernels run back to back however slowly the host (a debug build) queues
/// them.
struct Busy<'a, B: Gpu> {
    kernels: &'a B::Kernels,
    ty: GgmlType,
    w: DevicePtr,
    n_in: u32,
    n_out: u32,
    act: DevicePtr,
    out: DevicePtr,
}

impl<B: Gpu> Busy<'_, B> {
    fn run(&self, stream: &B::Stream) {
        for _ in 0..12 {
            // SAFETY: the buffers were made for one row of the head.
            unsafe {
                self.kernels
                    .matvec(
                        stream,
                        self.ty,
                        self.w.into(),
                        self.act,
                        self.out,
                        self.n_in,
                        self.n_out,
                        1,
                    )
                    .unwrap();
            }
        }
    }
}

/// Times `f` on `stream`, alone: microseconds of device time, median of `iters`.
fn time<B: Gpu>(
    device: &B::Device,
    stream: &B::Stream,
    busy: &Busy<'_, B>,
    iters: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> f64 {
    let (a, b) = (B::Event::timed(device).unwrap(), B::Event::timed(device).unwrap());
    let mut out = Vec::with_capacity(iters);
    for i in 0..iters + 3 {
        busy.run(stream);
        a.record(stream).unwrap();
        f().unwrap();
        b.record(stream).unwrap();
        b.synchronize().unwrap();
        if i >= 3 {
            out.push(f64::from(b.elapsed_ms_since(&a).unwrap()) * 1000.0);
        }
    }
    median(out)
}

/// The head: the first `rows` rows of the model's `output.weight` (or of `token_embd.weight`
/// where the head is tied), as the file stores them.
fn head_of(model: &Gguf, rows: Option<u32>) -> (GgmlType, u32, u32, Vec<u8>) {
    let t = model
        .tensor("output.weight")
        .or_else(|| model.tensor("token_embd.weight"))
        .expect("the model has a head");
    let (n_in, vocab) = (t.dims.get(0) as u32, t.dims.get(1) as u32);
    let rows = rows.unwrap_or(vocab).min(vocab);
    let data = model.data(t);
    let row_bytes = data.len() / vocab as usize;
    (t.ty, n_in, rows, data[..row_bytes * rows as usize].to_vec())
}

fn run<B: Gpu>(device: &B::Device, a: &Args)
where
    B::Device: GpuDevice<Gpu = B>,
{
    let gguf = Gguf::open(&a.drafter).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let model = Gguf::open(&a.model).unwrap();
    let (head_ty, head_in, head_rows, head_bytes) = head_of(&model, a.head_rows);
    assert_eq!(head_in as usize, c.n_embd, "the head's rows have the drafter's width");
    println!(
        "drafter {}: d {}, ff {}, {} layers, block {}, {} taps; head {head_ty} {head_rows} rows; \
         {} on {}",
        a.drafter.display(),
        c.n_embd,
        c.n_ff,
        c.n_layer,
        c.block,
        c.target_layers.len(),
        B::NAME,
        <B::Device as ares_gpu::Device<B>>::name(device)
    );
    let kernels = <B::Kernels as ares_gpu::Kernels<B>>::load(device).unwrap();
    let stream = <B::Stream as ares_gpu::Stream<B>>::new(device).unwrap();
    let head = B::DeviceBuffer::new(device, head_bytes.len() as u64).unwrap();
    head.write(0, &head_bytes).unwrap();
    let range = WeightRange::of(head_ty, &head_bytes);
    let busy_act = B::DeviceBuffer::new(
        device,
        <B::Kernels as ares_gpu::Kernels<B>>::quantized_activation_bytes(head_in, 8),
    )
    .unwrap();
    busy_act.write(0, &vec![0u8; busy_act.len() as usize]).unwrap();
    let busy_out = B::DeviceBuffer::new(device, u64::from(head_rows) * 4).unwrap();
    let busy = Busy::<B> {
        kernels: &kernels,
        ty: head_ty,
        w: head.ptr(),
        n_in: head_in,
        n_out: head_rows,
        act: busy_act.ptr(),
        out: busy_out.ptr(),
    };
    if a.products_only {
        products::<B>(device, &kernels, &stream, &busy, &c, &w, (head_ty, head_rows, &head), a);
        return;
    }
    let (d, taps) = (c.n_embd, c.target_layers.len());
    let mut rng = Rng(0x5eed_d1a5);
    let fill_rows = 512u32;
    let most_rows = a.rows.iter().copied().max().unwrap_or(1).max(fill_rows);
    let setup = DrafterSetup {
        max_slots: 1,
        max_rows: most_rows,
        window_rows: c.block as u32,
        head_rows,
        trees: true,
    };
    let room = <B::Device as ares_gpu::Device<B>>::room(device).unwrap();
    let mut ledger = Ledger::new("bench", room);
    let mask = rng.vec(d, 0.02);
    let mut drafter = Drafter::open(&c, &w, device, &kernels, &mut ledger, setup, mask).unwrap();
    let tap_rows =
        B::DeviceBuffer::new(device, u64::from(most_rows) * (taps * d * 4) as u64).unwrap();
    let values = rng.vec(most_rows as usize * taps * d, 1.0);
    tap_rows.write(0, &bytes(&values)).unwrap();
    // Step `rows` rows at `first..`: the taps (one stream of rows of `taps * d`, tap `t` at
    // column `t * d`) and the inject.
    let step = |drafter: &mut Drafter<B>, first: u32, rows: u32| -> Result<(), String> {
        let list: Vec<(u32, u32)> = (first..first + rows).map(|p| (0, p)).collect();
        drafter.begin_step(&stream, &list).map_err(|e| e.to_string())?;
        for t in 0..taps {
            let src = tap_rows.ptr().offset((t * d * 4) as u64);
            let pitch = (taps * d) as u32;
            drafter
                .tap(&kernels, &stream, t, src, 1, 0, pitch, 0, rows)
                .map_err(|e| e.to_string())?;
        }
        drafter.inject(&kernels, &stream).map_err(|e| e.to_string())
    };
    // The ring to `depth` positions.
    let mut at = 0;
    while at < a.depth {
        let rows = fill_rows.min(a.depth - at);
        step(&mut drafter, at, rows).unwrap();
        at += rows;
    }
    stream.synchronize().unwrap();
    for &rows in &a.rows {
        // Each step goes on from the last, as decode does: the ring is never reset.
        let us = time::<B>(device, &stream, &busy, a.iters, || {
            let first = at;
            at += rows;
            step(&mut drafter, first, rows)
        });
        println!("RES inject rows {rows}: {us:.1} us");
    }
    let anchor = rng.vec(d, 0.02);
    let embed = |_: u32| anchor.clone();
    let drafts = B::DeviceBuffer::new(device, 4096).unwrap();
    let seqs = [PassSeq {
        slot: 0,
        position: at,
        newest: 7,
        record_row: u32::MAX,
        wanted: c.drafts() as u32,
        place: 0,
    }];
    let mut hidden = (DevicePtr::NULL, 0u32);
    let us_layers = time::<B>(device, &stream, &busy, a.iters, || {
        hidden =
            drafter.pass_layers(&kernels, &stream, &seqs, &embed).map_err(|e| e.to_string())?;
        Ok(())
    });
    let (h, rows) = hidden;
    let us_head = time::<B>(device, &stream, &busy, a.iters, || {
        drafter
            .head_product(&kernels, &stream, head_ty, range, head.ptr().into(), h, rows)
            .map_err(|e| e.to_string())
    });
    let us_select = time::<B>(device, &stream, &busy, a.iters, || {
        drafter
            .pass_select(&kernels, &stream, DevicePtr::NULL, DevicePtr::NULL, drafts.ptr())
            .map_err(|e| e.to_string())
    });
    println!("RES pass layers ({} rows): {us_layers:.1} us", c.block);
    println!("RES pass head ({rows} rows of {head_rows}): {us_head:.1} us");
    println!("RES pass select (top {}, gate, walk): {us_select:.1} us", c.top_k);
    println!("RES pass total: {:.1} us", us_layers + us_head + us_select);
}

/// A matrix on the device as the file stores it.
struct Mat {
    ty: GgmlType,
    n_in: u32,
    n_out: u32,
    buf: DevicePtr,
    range: WeightRange,
}

/// What uploads a matrix: its type, columns, rows and bytes.
type Upload<'a> = dyn FnMut(GgmlType, usize, usize, &[u8]) -> Mat + 'a;

/// The drafter's products alone, as `Drafter::product_at` runs them (the same choice of path).
#[allow(clippy::too_many_arguments)]
fn products<B: Gpu>(
    device: &B::Device,
    kernels: &B::Kernels,
    stream: &B::Stream,
    busy: &Busy<'_, B>,
    c: &Config,
    w: &Weights<'_>,
    head: (GgmlType, u32, &B::DeviceBuffer),
    a: &Args,
) {
    let mut held = Vec::new();
    let mut up = |ty: GgmlType, n_in: usize, n_out: usize, data: &[u8]| -> Mat {
        let buf = B::DeviceBuffer::new(device, data.len() as u64).unwrap();
        buf.write(0, data).unwrap();
        let m = Mat {
            ty,
            n_in: n_in as u32,
            n_out: n_out as u32,
            buf: buf.ptr(),
            range: WeightRange::of(ty, data),
        };
        held.push(buf);
        m
    };
    let d = c.n_embd;
    let taps = c.target_layers.len();
    // The fusion's part of one tap: its columns of every row.
    let fc = &w.fc;
    let row_bytes = fc.bytes().len() / fc.rows();
    let seg = row_bytes / taps;
    let mut part = Vec::with_capacity(seg * fc.rows());
    for r in 0..fc.rows() {
        part.extend_from_slice(&fc.bytes()[r * row_bytes..r * row_bytes + seg]);
    }
    let fc_part = up(fc.ty(), d, fc.rows(), &part);
    let mat = |up: &mut Upload<'_>, m: &ares_model::files::Matrix<'_>| {
        up(m.ty(), m.cols(), m.rows(), m.bytes())
    };
    let l = &w.layers[0];
    let layer: Vec<Mat> =
        [&l.attn_conv_proj, &l.q, &l.k, &l.v, &l.out, &l.ffn_conv_proj, &l.gate, &l.up, &l.down]
            .into_iter()
            .map(|m| mat(&mut up, m))
            .collect();
    let kv = [mat(&mut up, &l.k), mat(&mut up, &l.v)];
    let gate = mat(&mut up, &w.selector_hidden);
    let (head_ty, head_rows, head_buf) = head;
    let head_mat = Mat {
        ty: head_ty,
        n_in: d as u32,
        n_out: head_rows,
        buf: head_buf.ptr(),
        range: WeightRange::Any,
    };
    let widest = [d, c.n_ff, c.n_head * c.head_dim, c.tap_values()].into_iter().max().unwrap();
    let most = 1024u32;
    let act_bytes =
        <B::Kernels as ares_gpu::Kernels<B>>::quantized_activation_bytes(widest as u32, most).max(
            <B::Kernels as ares_gpu::Kernels<B>>::prefill_activation_bytes(
                PrefillPath::F16,
                widest as u32,
                most,
            ),
        );
    let act = B::DeviceBuffer::new(device, act_bytes).unwrap();
    let x = B::DeviceBuffer::new(device, u64::from(most) * widest as u64 * 4).unwrap();
    let y = B::DeviceBuffer::new(device, u64::from(most) * head_rows.max(widest as u32) as u64 * 4)
        .unwrap();
    let mut rng = Rng(7);
    x.write(0, &bytes(&rng.vec(most as usize * widest, 0.5))).unwrap();
    let product = |m: &Mat, rows: u32| -> Result<(), String> {
        let (xp, yp, ap) = (x.ptr(), y.ptr(), act.ptr());
        // SAFETY: the buffers hold `most` rows of the widest width; the matrices are uploaded.
        unsafe {
            let path = if m.ty.is_quantized() && kernels.has_prefill_path(m.ty, PrefillPath::Int8) {
                Some(PrefillPath::Int8)
            } else {
                kernels.has_prefill_path(m.ty, PrefillPath::F16).then_some(PrefillPath::F16)
            };
            match path.and_then(|path| m.range.path(Some(path))) {
                Some(path) if rows > MAX_BATCH => {
                    kernels
                        .prepare_prefill_activations(stream, path, xp, ap, m.n_in, rows)
                        .map_err(|e| e.to_string())?;
                    kernels
                        .matmul(stream, m.ty, path, m.buf.into(), ap, yp, m.n_in, m.n_out, rows)
                        .map_err(|e| e.to_string())?;
                }
                _ => {
                    for first in (0..rows).step_by(MAX_BATCH as usize) {
                        let n = (rows - first).min(MAX_BATCH);
                        kernels
                            .quantize_activations(stream, xp, ap, m.n_in, n)
                            .map_err(|e| e.to_string())?;
                        kernels
                            .matvec(stream, m.ty, m.buf.into(), ap, yp, m.n_in, m.n_out, n)
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        Ok(())
    };
    println!("products of the drafter on {}", B::NAME);
    for &rows in &a.rows {
        let us = time::<B>(device, stream, busy, a.iters, || {
            for _ in 0..taps {
                product(&fc_part, rows)?;
            }
            for _ in 0..c.n_layer {
                product(&kv[0], rows)?;
                product(&kv[1], rows)?;
            }
            Ok(())
        });
        println!("RES products inject rows {rows}: {us:.1} us");
    }
    let rows = c.block as u32;
    let us = time::<B>(device, stream, busy, a.iters, || {
        for _ in 0..c.n_layer {
            for m in &layer {
                product(m, rows)?;
            }
        }
        Ok(())
    });
    println!("RES products pass layers ({rows} rows): {us:.1} us");
    for (i, m) in layer.iter().enumerate() {
        let us = time::<B>(device, stream, busy, a.iters, || product(m, rows));
        println!("RES   product {i} {} {}x{} rows {rows}: {us:.1} us", m.ty, m.n_in, m.n_out);
    }
    let drafted = c.drafts() as u32;
    let us = time::<B>(device, stream, busy, a.iters, || product(&head_mat, drafted));
    println!("RES products head ({drafted} rows of {head_rows}): {us:.1} us");
    let us = time::<B>(device, stream, busy, a.iters, || product(&gate, drafted));
    println!("RES products selector gate ({drafted} rows): {us:.1} us");
    drop(held);
}

fn main() {
    let a = args();
    match a.backend.as_str() {
        "cuda" => {
            let ordinal: u32 = a.device.parse().expect("--device N on CUDA");
            let device = ares_cuda::Device::open(ordinal, ares_cuda::Wait::Block).unwrap();
            run::<Cuda>(&device, &a);
        }
        "vulkan" => {
            let infos = ares_vulkan::devices().unwrap();
            // An ordinal of the list, else a part of a device's name ("RTX 4070").
            let ordinal = a.device.parse::<u32>().ok().filter(|o| (*o as usize) < infos.len());
            let ordinal = ordinal.unwrap_or_else(|| {
                infos
                    .iter()
                    .position(|i| i.name.contains(&a.device))
                    .unwrap_or_else(|| panic!("no Vulkan device named {}", a.device))
                    as u32
            });
            let device = ares_vulkan::Device::open(ordinal).unwrap();
            run::<Vulkan>(&device, &a);
        }
        other => panic!("--backend {other}"),
    }
    // The driver has crashed when a device was destroyed at exit.
    std::process::exit(0);
}
