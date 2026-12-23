//! The DFlash drafter's kernels through `ares_gpu`'s trait ([`DflashKernels`]): every kernel
//! once, written once for any backend, on CUDA and on Vulkan, and the two backends held to each
//! other. Each backend's kernels are held to formulas in their own crate
//! (`crates/cuda/tests/`, `crates/vulkan/tests/dflash.rs`); what this adds is that the trait
//! reaches the kernels with every argument in its place on both backends, in the shapes of the
//! 27B's drafter.
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test dflash_traits -- --test-threads=1
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_gpu::{
    Cuda, DeviceBuffer as _, DevicePtr, DflashKernels as _, DflashSelect, DflashSeq, Gpu, Ring,
    Selector, Stream as _, Vulkan,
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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn floats(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A device's buffers and stream for one run of the kernels.
struct Step<'a, B: Gpu> {
    device: &'a B::Device,
    stream: B::Stream,
    buffers: Vec<B::DeviceBuffer>,
}

impl<'a, B: Gpu> Step<'a, B> {
    fn new(device: &'a B::Device) -> Self {
        Self { device, stream: B::Stream::new(device).unwrap(), buffers: Vec::new() }
    }

    fn put(&mut self, bytes: &[u8]) -> usize {
        let buffer = B::DeviceBuffer::new(self.device, bytes.len().max(16) as u64).unwrap();
        if !bytes.is_empty() {
            buffer.write(0, bytes).unwrap();
        }
        self.buffers.push(buffer);
        self.buffers.len() - 1
    }

    fn at(&self, buffer: usize) -> DevicePtr {
        self.buffers[buffer].ptr()
    }

    fn read(&self, buffer: usize, bytes: usize) -> Vec<u8> {
        self.stream.synchronize().unwrap();
        let mut out = vec![0u8; bytes];
        self.buffers[buffer].read(0, &mut out).unwrap();
        out
    }

    fn read_floats(&self, buffer: usize, n: usize) -> Vec<f32> {
        let bytes = self.read(buffer, 4 * n);
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn read_words(&self, buffer: usize, n: usize) -> Vec<u32> {
        let bytes = self.read(buffer, 4 * n);
        bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    }
}

#[derive(Default)]
struct Outputs {
    exact_floats: Vec<(&'static str, Vec<f32>)>,
    exact_words: Vec<(&'static str, Vec<u32>)>,
    exact_bytes: Vec<(&'static str, Vec<u8>)>,
    ulp_floats: Vec<(&'static str, Vec<f32>)>,
    tol_floats: Vec<(&'static str, Vec<f32>)>,
    /// Heads turned by their rows' positions: the values, each row's position and the values of
    /// a head.
    turned: Vec<(&'static str, Vec<f32>, Vec<u32>, usize)>,
}

/// Runs every DFlash kernel once through the facade in the shapes of the 27B's drafter:
/// width 5120, 32 heads over 8 KV heads of 128, blocks of 8, selector rank 256, 16 candidates,
/// a ring of 2 slots and 5 layers, and a head of 4,096 columns.
fn dflash_run<B: Gpu>(device: &B::Device) -> Outputs {
    let mut s = Step::<B>::new(device);
    let kernels = <B::DflashKernels as ares_gpu::DflashKernels<B>>::load(device).unwrap();
    let mut rng = Rng(0x5eed_d1a5);
    let mut out = Outputs::default();

    let d = 5120u32;
    let heads = 32u32;
    let kv_heads = 8u32;
    let dim = 128u32;
    let block = 8u32;
    let slots = 2u32;
    let layers = 5u32;
    let cells = 40u32;
    let window = 32u32;
    let k = 16u32;
    let rank = 256u32;
    let vocab = 4096u32;
    let kv = kv_heads * dim;

    // tap: 4 streams of 8 rows of 5120 values.
    {
        let rows = block;
        let streams = 4u32;
        let row_pitch = d;
        let stream_pitch = u64::from(rows) * u64::from(row_pitch);
        let src = rng.floats((streams * rows * d) as usize);
        let src_b = s.put(&floats(&src));
        let dst_b = s.put(&vec![0u8; (rows * d) as usize * 4]);
        unsafe {
            kernels
                .tap(
                    &s.stream,
                    s.at(src_b),
                    streams,
                    stream_pitch,
                    row_pitch,
                    s.at(dst_b),
                    d,
                    d,
                    rows,
                )
                .unwrap();
        }
        out.exact_floats.push(("tap", s.read_floats(dst_b, (rows * d) as usize)));
    }

    // conv: two sequences of a block, kernel 2, group 16, side 0.
    {
        let rows = 2 * block;
        let (group, kernel, side) = (16u32, 2u32, 0u32);
        let groups = d / group;
        let values = groups * kernel * 2;
        let x = rng.floats((rows * d) as usize);
        let dynamic = rng.floats((rows * values) as usize);
        let base = rng.floats((2 * kernel * d) as usize);
        let x_b = s.put(&floats(&x));
        let dyn_b = s.put(&floats(&dynamic));
        let base_b = s.put(&floats(&base));
        let y_b = s.put(&vec![0u8; (rows * d) as usize * 4]);
        unsafe {
            kernels
                .conv(
                    &s.stream,
                    s.at(x_b),
                    s.at(dyn_b),
                    s.at(base_b),
                    s.at(y_b),
                    d,
                    group,
                    kernel,
                    side,
                    block,
                    rows,
                )
                .unwrap();
        }
        out.ulp_floats.push(("conv", s.read_floats(y_b, (rows * d) as usize)));
    }

    // head_norm_rope: 16 rows of 32 heads, with the norm.
    let rows = slots * block;
    {
        let norm = rng.floats(dim as usize);
        let x = rng.floats((rows * heads * dim) as usize);
        let positions: Vec<u32> = (0..rows).map(|r| r * 37 + 3).collect();
        let x_b = s.put(&floats(&x));
        let norm_b = s.put(&floats(&norm));
        let pos_b = s.put(&words(&positions));
        unsafe {
            kernels
                .head_norm_rope(
                    &s.stream,
                    s.at(x_b),
                    Some(s.at(norm_b)),
                    heads,
                    dim,
                    s.at(pos_b),
                    1e7,
                    1e-6,
                    rows,
                )
                .unwrap();
        }
        let turned = s.read_floats(x_b, (rows * heads * dim) as usize);
        out.turned.push(("head_norm_rope", turned, positions, (heads * dim) as usize));
    }

    // ring_write: two slots of five layers, a row with no slot skipped, positions wrapping cells.
    let ring_size = (Ring::slot_bytes(layers, cells, kv) * u64::from(slots)) as usize;
    let ring_b;
    {
        let slots_arr: Vec<u32> =
            (0..rows).map(|r| if r % 5 == 0 { u32::MAX } else { r % slots }).collect();
        let positions: Vec<u32> = (0..rows).map(|r| (r * 7 + 5) % cells).collect();
        let kvec = rng.floats((rows * kv) as usize);
        let vvec = rng.floats((rows * kv) as usize);
        let k_b = s.put(&floats(&kvec));
        let v_b = s.put(&floats(&vvec));
        let slots_b = s.put(&words(&slots_arr));
        let pos_b = s.put(&words(&positions));
        ring_b = s.put(&vec![0u8; ring_size]);
        let ring = Ring { ptr: s.at(ring_b), layers, cells, kv };
        unsafe {
            kernels
                .ring_write(
                    &s.stream,
                    s.at(k_b),
                    s.at(v_b),
                    &ring,
                    s.at(slots_b),
                    s.at(pos_b),
                    2,
                    rows,
                )
                .unwrap();
        }
        out.exact_bytes.push(("ring_write", s.read(ring_b, ring_size)));
    }

    // attend: two sequences over the ring and their blocks.
    {
        let seqs = [
            DflashSeq { slot: 0, position: 39, from: 0 },
            DflashSeq { slot: 1, position: 25, from: 0 },
        ];
        let n = seqs.len() as u32;
        let q = rng.floats((n * block * heads * dim) as usize);
        let kvec = rng.floats((n * block * kv) as usize);
        let vvec = rng.floats((n * block * kv) as usize);
        let q_b = s.put(&floats(&q));
        let k_b = s.put(&floats(&kvec));
        let v_b = s.put(&floats(&vvec));
        let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
        let seqs_b = s.put(&seq_bytes);
        let out_b = s.put(&vec![0u8; (n * block * heads * dim) as usize * 4]);
        let scratch = B::DflashKernels::attend_scratch_bytes(n, heads, block, window);
        let scratch_b = s.put(&vec![0u8; scratch as usize]);
        let ring = Ring { ptr: s.at(ring_b), layers, cells, kv };
        unsafe {
            kernels
                .attend(
                    &s.stream,
                    s.at(q_b),
                    s.at(k_b),
                    s.at(v_b),
                    &ring,
                    s.at(out_b),
                    s.at(seqs_b),
                    s.at(scratch_b),
                    1,
                    window,
                    block,
                    false,
                    heads,
                    kv_heads,
                    n,
                )
                .unwrap();
        }
        out.tol_floats.push(("attend", s.read_floats(out_b, (n * block * heads * dim) as usize)));
    }

    // swiglu over the feed-forward width of a block of rows.
    {
        let n = block * 17408;
        let gate = rng.floats(n as usize);
        let up = rng.floats(n as usize);
        let gate_b = s.put(&floats(&gate));
        let up_b = s.put(&floats(&up));
        let out_b = s.put(&vec![0u8; n as usize * 4]);
        unsafe {
            kernels.swiglu(&s.stream, s.at(gate_b), s.at(up_b), s.at(out_b), n).unwrap();
        }
        out.ulp_floats.push(("swiglu", s.read_floats(out_b, n as usize)));
    }

    // top: the best 16 of 4,096 columns for a row per drafted place, stride padded.
    let n_cols = 4096u32;
    let stride = 4100u32;
    let rows = slots * block;
    {
        let logits = rng.floats((rows * stride) as usize);
        let logits_b = s.put(&floats(&logits));
        let cols_b = s.put(&vec![0u8; (rows * k) as usize * 4]);
        let vals_b = s.put(&vec![0u8; (rows * k) as usize * 4]);
        let scratch = B::DflashKernels::top_scratch_bytes(rows, n_cols, k);
        let scratch_b = s.put(&vec![0u8; scratch as usize]);
        unsafe {
            kernels
                .top(
                    &s.stream,
                    s.at(logits_b),
                    n_cols,
                    stride,
                    k,
                    s.at(cols_b),
                    s.at(vals_b),
                    s.at(scratch_b),
                    rows,
                )
                .unwrap();
        }
        out.exact_words.push(("top cols", s.read_words(cols_b, (rows * k) as usize)));
        out.exact_floats.push(("top vals", s.read_floats(vals_b, (rows * k) as usize)));
    }

    // select and tree: two sequences of a block, BF16 tables of 4,096 tokens by 256 values.
    let positions = block;
    let seqs = [
        DflashSelect { newest: 17, record_row: 0, wanted: 4, place: 0 },
        DflashSelect { newest: 29, record_row: u32::MAX, wanted: 8, place: 8 },
    ];
    let per_tokens = seqs.len() as u32 * positions * k;
    let cols: Vec<u32> = (0..per_tokens).map(|_| rng.below(vocab as usize) as u32).collect();
    let vals = rng.floats(per_tokens as usize);
    let gate = rng.floats((seqs.len() as u32 * positions * rank) as usize);
    let table_values = (vocab * rank) as usize;
    let bf16 = |values: &[f32]| -> Vec<u8> {
        values.iter().flat_map(|v| ares_quant::f32_to_bf16(*v).to_le_bytes()).collect()
    };
    let succ_bytes = bf16(&rng.floats(table_values));
    let pred_bytes = bf16(&rng.floats(table_values));
    let cols_b = s.put(&words(&cols));
    let vals_b = s.put(&floats(&vals));
    let gate_b = s.put(&floats(&gate));
    let succ_b = s.put(&succ_bytes);
    let pred_b = s.put(&pred_bytes);
    let seq_bytes: Vec<u8> = seqs.iter().flat_map(|s| s.to_bytes()).collect();
    let seqs_b = s.put(&seq_bytes);
    let lattice_len = seqs.len() * positions as usize * (k + k * k) as usize;
    let lattice_b = s.put(&vec![0u8; lattice_len * 4]);
    let record_len = 16usize;
    let record_b = s.put(&words(&vec![0xdead_beefu32; record_len]));
    let drafted_total = seqs.iter().map(|s| (s.place + s.wanted) as usize).max().unwrap();
    let drafts_b = s.put(&words(&vec![0xdead_beefu32; drafted_total]));
    let probs_b = s.put(&vec![0u8; drafted_total * 4]);
    let selector = Selector {
        successor: s.at(succ_b),
        predecessor: s.at(pred_b),
        ty: GgmlType::BF16.id(),
        row_bytes: rank * 2,
        rank,
        top_k: k,
    };
    unsafe {
        kernels
            .select(
                &s.stream,
                s.at(cols_b),
                s.at(vals_b),
                s.at(gate_b),
                DevicePtr::NULL,
                &selector,
                positions,
                s.at(seqs_b),
                s.at(lattice_b),
                s.at(record_b),
                s.at(drafts_b),
                s.at(probs_b),
                seqs.len() as u32,
            )
            .unwrap();
    }
    out.exact_words.push(("select drafts", s.read_words(drafts_b, drafted_total)));
    out.exact_words.push(("select records", s.read_words(record_b, record_len)));
    // The lattice: per position the k token ids (exact) and the k * k scores.
    let lattice = s.read_floats(lattice_b, lattice_len);
    let lattice_stride = (k + k * k) as usize;
    let (mut tokens, mut scores) = (Vec::new(), Vec::new());
    for (at, v) in lattice.iter().enumerate() {
        match at % lattice_stride < k as usize {
            true => tokens.push(v.to_bits()),
            false => scores.push(*v),
        }
    }
    out.exact_words.push(("select lattice tokens", tokens));
    out.tol_floats.push(("select scores", scores));
    out.tol_floats.push(("select probs", s.read_floats(probs_b, drafted_total)));
    let tree_b = s.put(&vec![0u8; drafted_total * 16]);
    unsafe {
        kernels
            .tree(
                &s.stream,
                s.at(vals_b),
                s.at(lattice_b),
                s.at(seqs_b),
                k,
                positions,
                s.at(tree_b),
                seqs.len() as u32,
            )
            .unwrap();
    }
    let tree_bytes = s.read(tree_b, drafted_total * 16);
    let mut structure = Vec::with_capacity(drafted_total * 3);
    let mut chance = Vec::with_capacity(drafted_total);
    for at in 0..drafted_total {
        let b = &tree_bytes[at * 16..(at + 1) * 16];
        let word = |off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        structure.extend([word(0), word(4), word(8)]);
        chance.push(f32::from_bits(word(12)));
    }
    out.exact_words.push(("tree structure", structure));
    out.tol_floats.push(("tree chances", chance));
    out
}

fn ulps(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    let ordered = |x: f32| -> i64 {
        let bits = x.to_bits();
        if bits & 0x8000_0000 != 0 {
            0x8000_0000i64 - (bits & 0x7fff_ffff) as i64
        } else {
            0x8000_0000i64 + bits as i64
        }
    };
    (ordered(a) - ordered(b)).unsigned_abs() as u32
}

/// Holds the outputs of both backends to each other, and fails with every output that parts (and
/// how far the closest output of each kind is) rather than with the first.
fn agree(cuda: &Outputs, vulkan: &Outputs) {
    let mut parted = Vec::new();
    for ((name, a), (_, b)) in cuda.exact_floats.iter().zip(&vulkan.exact_floats) {
        assert_eq!(a.len(), b.len(), "{name}: length");
        if let Some((at, (x, y))) =
            a.iter().zip(b).enumerate().find(|(_, (x, y))| x.to_bits() != y.to_bits())
        {
            parted.push(format!("{name}: at {at}, {x} against {y}"));
        }
    }
    for ((name, a), (_, b)) in cuda.exact_words.iter().zip(&vulkan.exact_words) {
        if a != b {
            let at = a.iter().zip(b).position(|(x, y)| x != y);
            parted.push(format!(
                "{name}: first difference at {at:?} (lengths {} {})",
                a.len(),
                b.len()
            ));
        }
    }
    for ((name, a), (_, b)) in cuda.exact_bytes.iter().zip(&vulkan.exact_bytes) {
        if a != b {
            parted.push(format!("{name}: the bytes differ"));
        }
    }
    for ((name, a), (_, b)) in cuda.ulp_floats.iter().zip(&vulkan.ulp_floats) {
        assert_eq!(a.len(), b.len(), "{name}: length");
        let (at, most) = (0..a.len())
            .map(|at| (at, ulps(a[at], b[at])))
            .fold((0, 0), |m, d| if d.1 > m.1 { d } else { m });
        // SwiGLU takes each device's exponential: Vulkan's is within 4 ulp of the library's (its
        // own test), CUDA's `expf` within 2. The convolution parts only by a fused product.
        let bound = if *name == "swiglu" { 6 } else { 2 };
        eprintln!("RES {name}: {most} ulp at most, within {bound}");
        if most > bound {
            parted.push(format!("{name}: at {at}, {} against {}, {most} ulp", a[at], b[at]));
        }
    }
    for ((name, a), (_, b)) in cuda.tol_floats.iter().zip(&vulkan.tol_floats) {
        assert_eq!(a.len(), b.len(), "{name}: length");
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        // The scores within 1e-5 of the largest, the others within 1e-5.
        let limit = if *name == "select scores" { 1e-5 * scale } else { 1e-5 };
        let most = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("RES {name}: {most:e} at most, within {limit:e}");
        if let Some((at, (x, y))) = a
            .iter()
            .zip(b)
            .enumerate()
            .find(|(_, (x, y))| !x.is_finite() || !y.is_finite() || (*x - *y).abs() > limit)
        {
            parted.push(format!("{name}: at {at}, {x} against {y}"));
        }
    }
    // CUDA's frequency is `powf`'s, within an ulp of the one Vulkan rounds once from double (and
    // the CPU reference takes): an ulp of the frequency turns a pair at position p by about p ulp
    // of its angle. So a head agrees within (p + 4) ulp of its largest value, not within ulps of
    // each value; Vulkan's own test holds its turn to 2 ulp of the reference.
    for ((name, a, positions, per_row), (_, b, ..)) in cuda.turned.iter().zip(&vulkan.turned) {
        assert_eq!(a.len(), b.len(), "{name}: length");
        let mut most = 0f32;
        let mut first = None;
        for (row, (x, y)) in a.chunks(*per_row).zip(b.chunks(*per_row)).enumerate() {
            let head = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let limit = f32::EPSILON * head * (positions[row] as f32 + 4.0);
            for (at, (x, y)) in x.iter().zip(y).enumerate() {
                let off = (x - y).abs();
                most = most.max(off / (f32::EPSILON * head));
                if (!x.is_finite() || !y.is_finite() || off > limit) && first.is_none() {
                    first = Some(format!(
                        "{name}: row {row} (position {}), at {at}, {x} against {y}",
                        positions[row]
                    ));
                }
            }
        }
        eprintln!("RES {name}: {most:.1} ulp of a head's largest value at most");
        parted.extend(first);
    }
    assert!(parted.is_empty(), "the backends part:\n{}", parted.join("\n"));
}

#[test]
fn every_dflash_kernel_agrees_through_the_trait_on_both_backends() {
    if std::env::var_os("ARES_TEST_CUDA").is_none()
        || std::env::var_os("ARES_TEST_VULKAN").is_none()
    {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and ARES_TEST_VULKAN=1 to compare both backends");
        return;
    }
    let cuda = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    let cuda_out = dflash_run::<Cuda>(&cuda);
    let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
    let Some(&ordinal) = ordinals.first() else {
        eprintln!("skipped on Vulkan: the switches leave no device (the reasons are above)");
        return;
    };
    leave_at_exit();
    let vulkan = ares_vulkan::Device::open(ordinal).unwrap();
    let vulkan_out = dflash_run::<Vulkan>(&vulkan);
    agree(&cuda_out, &vulkan_out);
    // Keep the device to the end of the process (see `leave`).
    std::mem::forget(vulkan);
}
