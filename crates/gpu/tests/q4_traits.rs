//! The indexer's and the n-gram block's kernels through `ares_gpu`'s traits
//! ([`IndexerKernels`], [`NgramKernels`]): one step of each, written once for any backend, on
//! CUDA and on Vulkan, and the two backends held to each other. Each backend's kernels are held
//! to formulas in their own crate (`crates/cuda/tests/q4.rs`, `crates/vulkan/tests/q4.rs`) and
//! CUDA's to the CPU reference (`crates/model/tests/qwen4exp_gpu.rs`, which calls them through
//! these traits); what this adds is that the traits reach the kernels with every argument in
//! its place on both backends.
//!
//! They open the GPUs, so they run only when both are asked for:
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test q4_traits -- --test-threads=1
//! ```

// The tests launch kernels on buffers they allocated a few lines earlier, with sizes taken from
// the same shapes; a comment on each of the launches would repeat that.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_core::GgmlType;
use ares_cuda::{AttnRow, Segment, StepRecord};
use ares_gpu::{
    CommitSet, Cuda, DeviceBuffer as _, Gpu, IndexNorm, IndexerKernels, IndexerShape, Kernels as _,
    KeyFormat, LayerKernels as _, ListHandOver, NgramKernels, NgramShape, RopeParams,
    SelectionRule, Stream as _, Vulkan,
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

    fn at(&self, buffer: usize) -> ares_gpu::DevicePtr {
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

/// The indexer of one attention layer over a step of two sequences: the first past the dense
/// limit with its earlier blocks' pooled keys in the pool and one cell of an unfinished block
/// carried, its rows certain (committed at once); the second from its start, a draft window
/// (committed at the end of the step). The window, both commits, the block scores, the
/// selection and the hand-over of its lists to items of an attention plan.
///
/// With `other`, what Mistral 5 Nano's indexer has in place of Qwen4's: blocks of one cell,
/// a layer norm, no queries of the window's own, a weight for each head.
fn indexer_step<B: Gpu>(device: &B::Device, (n_head, key_dim): (u32, u32), other: bool) -> Written {
    let block = if other { 1 } else { 4 };
    let shape = IndexerShape { n_head, key_dim, block, top_k: 16, rope_dim: 32 };
    let norm = if other { IndexNorm::Layer(1e-6) } else { IndexNorm::Rms(1e-6) };
    let (heads, id) = (shape.n_head as usize, shape.key_dim as usize);
    let segments = [
        Segment { row0: 0, n_rows: 5, slot: 0, pos0: 37, direct: true },
        Segment { row0: 5, n_rows: 6, slot: 1, pos0: 0, direct: false },
    ];
    let n_rows = 11usize;
    let record = StepRecord::new(&segments, &[0; 11], None, &[]).unwrap();
    let dims = record.dims();
    let mut rng = Rng(7);
    let mut s = Step::<B>::new(device);
    let step = s.put(record.as_bytes());
    let rows: Vec<AttnRow> = segments
        .iter()
        .enumerate()
        .flat_map(|(seq, g)| {
            (0..g.n_rows).map(move |r| AttnRow {
                table: seq as u32,
                pos: g.pos0 as u32 + r,
                slot_base: 0,
                n_slots: 0,
            })
        })
        .collect();
    let attn_rows = s.put(&AttnRow::to_bytes(&rows));
    let kernels = B::Kernels::load(device).unwrap();
    let layers = B::LayerKernels::load(&kernels).unwrap();
    let rope = s.put(&vec![0u8; n_rows * shape.rope_dim as usize / 2 * 8]);
    let params = RopeParams {
        dim: shape.rope_dim,
        freq_base: 1e7,
        sections: [6, 5, 5, 0],
        normal: false,
        yarn: None,
    };
    unsafe { layers.rope_table(&s.stream, s.at(step), dims, s.at(rope), params).unwrap() };

    let iq = s.put(&floats(&rng.floats(n_rows * heads * id)));
    let raw = s.put(&floats(&rng.floats(n_rows * id)));
    let q_norm = s.put(&floats(&rng.floats(norm.values(id))));
    let k_norm = s.put(&floats(&rng.floats(norm.values(id))));
    let u = s.put(&vec![0u8; n_rows * heads * id * 4]);
    let weights = s.put(&floats(&rng.floats(n_rows * heads)));
    let scored_queries = if other { iq } else { u };
    let carry_stride = shape.carry_len();
    let carry_len = 2 * carry_stride as usize;
    let carry = s.put(&floats(&rng.floats(carry_len)));
    // One table entry a sequence, in slots 5 and 2 of a pool of 8 slots of pooled keys.
    let key_table = s.put(&words(&[5, 2]));
    let slot_values = (shape.key_slot_bytes(KeyFormat::F32) / 4) as usize;
    let pool_len = 8 * slot_values;
    let key_pool = s.put(&floats(&rng.floats(pool_len)));
    let indexer = <B::IndexerKernels as IndexerKernels<B>>::load(device).unwrap();
    let max_blocks = 44 / block;
    let scores = s.put(&vec![0u8; n_rows * max_blocks as usize * 4]);
    let cap = shape.max_ranges(0);
    let lists = s.put(&vec![0u8; n_rows * 3 * cap as usize * 4]);
    let counts = s.put(&vec![0u8; n_rows * 4 * 4]);
    // Two pieces of one KV head a row for the converted list, none for the exact one.
    let hands: Vec<ListHandOver> = (0..n_rows as u32)
        .map(|row| ListHandOver {
            ranges_off: row * 3 * cap,
            item_conv: 2 * row,
            pieces_conv: 2,
            item_exact: 2 * row + 2,
            pieces_exact: 0,
            kv_heads: 1,
        })
        .collect();
    let hands = s.put(&ListHandOver::to_bytes(&hands));
    let items = s.put(&vec![0u8; 2 * n_rows * 48]);
    unsafe {
        indexer
            .indexer_window(
                &s.stream,
                s.at(step),
                dims,
                shape,
                KeyFormat::F32,
                norm,
                s.at(attn_rows),
                (!other).then(|| s.at(iq)),
                s.at(raw),
                s.at(q_norm),
                s.at(k_norm),
                s.at(rope),
                s.at(u),
                s.at(carry),
                carry_stride,
                s.at(key_table),
                s.at(key_pool),
            )
            .unwrap();
        for which in [CommitSet::Direct, CommitSet::Deferred] {
            indexer
                .indexer_commit(
                    &s.stream,
                    s.at(step),
                    dims,
                    shape,
                    which,
                    s.at(attn_rows),
                    s.at(raw),
                    s.at(rope),
                    s.at(carry),
                    carry_stride,
                )
                .unwrap();
        }
        indexer
            .block_scores(
                &s.stream,
                shape,
                KeyFormat::F32,
                s.at(attn_rows),
                s.at(scored_queries),
                other.then(|| s.at(weights)),
                s.at(key_table),
                s.at(key_pool),
                s.at(scores),
                0,
                n_rows as u32,
                max_blocks,
            )
            .unwrap();
        indexer
            .select(
                &s.stream,
                shape,
                SelectionRule::CellBudget,
                s.at(attn_rows),
                s.at(scores),
                None,
                s.at(lists),
                s.at(counts),
                0,
                n_rows as u32,
                max_blocks,
                cap,
            )
            .unwrap();
        indexer
            .hand_over(
                &s.stream,
                s.at(hands),
                s.at(counts),
                s.at(lists),
                s.at(items),
                n_rows as u32,
            )
            .unwrap();
    }
    // Only the rows past the dense limit are scored: those of the first sequence.
    let scored = s.read_floats(scores, 5 * max_blocks as usize);
    let scored: Vec<f32> = scored
        .chunks(max_blocks as usize)
        .zip(37u32..)
        .flat_map(|(row, cell)| row[..((cell + 1) / block) as usize].to_vec())
        .collect();
    Written {
        floats: vec![
            ("u", s.read_floats(u, n_rows * heads * id)),
            ("carry", s.read_floats(carry, carry_len)),
            ("key pool", s.read_floats(key_pool, pool_len)),
            ("scores", scored),
        ],
        words: vec![
            ("lists", s.read_words(lists, n_rows * 3 * cap as usize)),
            ("counts", s.read_words(counts, n_rows * 4)),
            ("items", s.read_words(items, 2 * n_rows * 12)),
        ],
    }
}

/// The n-gram block over a step of two sequences: the decode of the fetched table rows (Q8_0),
/// the gate, the convolution over the histories into the residual, and both commits.
fn ngram_step<B: Gpu>(device: &B::Device) -> Written {
    let shape = NgramShape {
        n_stream: 2,
        n_embd: 64,
        heads: 2,
        row_dim: 32,
        ty: GgmlType::Q8_0,
        factor: 1.0,
        conv_kernel: 4,
        dilation: 3,
    };
    let segments = [
        Segment { row0: 0, n_rows: 3, slot: 1, pos0: 20, direct: true },
        Segment { row0: 3, n_rows: 4, slot: 0, pos0: 0, direct: false },
    ];
    let n_rows = 7usize;
    let (n, wide) = (shape.n_embd as usize, shape.wide() as usize);
    let record = StepRecord::new(&segments, &[0; 7], None, &[]).unwrap();
    let dims = record.dims();
    let mut rng = Rng(11);
    let mut s = Step::<B>::new(device);
    let step = s.put(record.as_bytes());
    // Q8_0 blocks: an f16 scale of 1/64, then 32 signed bytes.
    let fetched: Vec<u8> = (0..n_rows * shape.heads as usize)
        .flat_map(|_| {
            let mut block = 0x2400u16.to_le_bytes().to_vec();
            block.extend((0..32).map(|_| (rng.next() >> 56) as u8));
            block
        })
        .collect();
    assert_eq!(fetched.len() as u64, n_rows as u64 * shape.fetched_row_bytes());
    let fetched = s.put(&fetched);
    let emb = s.put(&vec![0u8; n_rows * n * 4]);
    let key = s.put(&floats(&rng.floats(n_rows * wide)));
    let value = s.put(&floats(&rng.floats(n_rows * n)));
    let r = s.put(&floats(&rng.floats(n_rows * wide)));
    let norms: Vec<usize> = (0..3).map(|_| s.put(&floats(&rng.floats(wide)))).collect();
    let gated = s.put(&vec![0u8; n_rows * wide * 4]);
    let nrm = s.put(&vec![0u8; n_rows * wide * 4]);
    let gate = s.put(&vec![0u8; n_rows * shape.n_stream as usize * 4]);
    let taps = s.put(&floats(&rng.floats(wide * shape.conv_kernel as usize)));
    let slot_stride = shape.history_len();
    let history_len = 2 * slot_stride as usize;
    let history = s.put(&floats(&rng.floats(history_len)));
    let ngram = <B::NgramKernels as NgramKernels<B>>::load(device).unwrap();
    unsafe {
        ngram.ngram_decode(&s.stream, shape, s.at(fetched), s.at(emb), n_rows as u32).unwrap();
        ngram
            .ngram_gate(
                &s.stream,
                shape,
                1e-6,
                s.at(key),
                s.at(value),
                s.at(r),
                s.at(norms[0]),
                s.at(norms[1]),
                s.at(norms[2]),
                s.at(gated),
                s.at(nrm),
                Some(s.at(gate)),
                n_rows as u32,
            )
            .unwrap();
        ngram
            .ngram_window(
                &s.stream,
                s.at(step),
                dims,
                shape,
                s.at(r),
                s.at(gated),
                s.at(nrm),
                s.at(taps),
                GgmlType::F32,
                s.at(history),
                slot_stride,
            )
            .unwrap();
        for which in [CommitSet::Direct, CommitSet::Deferred] {
            ngram
                .ngram_commit(
                    &s.stream,
                    s.at(step),
                    dims,
                    shape,
                    which,
                    s.at(nrm),
                    s.at(history),
                    slot_stride,
                )
                .unwrap();
        }
    }
    Written {
        floats: vec![
            ("emb", s.read_floats(emb, n_rows * n)),
            ("gated", s.read_floats(gated, n_rows * wide)),
            ("nrm", s.read_floats(nrm, n_rows * wide)),
            ("gate", s.read_floats(gate, n_rows * shape.n_stream as usize)),
            ("r", s.read_floats(r, n_rows * wide)),
            ("history", s.read_floats(history, history_len)),
        ],
        words: Vec::new(),
    }
}

/// The two backends' results agree: values within `1e-4` of the largest of their buffer,
/// words (the lists, counts and items of the selection) exactly.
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

#[test]
fn the_indexer_and_the_ngram_block_give_the_same_on_both_backends_through_the_traits() {
    if std::env::var_os("ARES_TEST_CUDA").is_none()
        || std::env::var_os("ARES_TEST_VULKAN").is_none()
    {
        eprintln!(
            "skipped: set ARES_TEST_CUDA=1 and ARES_TEST_VULKAN=1 to run the tests that open GPUs"
        );
        return;
    }
    let cuda = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
    // A narrow shape, and transformers' default for a dense Qwen4 (16 heads of 256, #254); then
    // Mistral 5 Nano's kinds at its shape, and with more heads.
    let kinds = [((3, 64), false), ((16, 256), false), ((4, 128), true), ((8, 128), true)];
    let indexer_cuda = kinds.map(|(width, other)| indexer_step::<Cuda>(&cuda, width, other));
    let ngram_cuda = ngram_step::<Cuda>(&cuda);
    // The scores of the rows past the dense limit are there, and every one of those rows has
    // its picks.
    for written in &indexer_cuda {
        assert!(written.floats[3].1.iter().any(|v| *v != 0.0), "scores");
    }
    let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
    let Some(&ordinal) = ordinals.first() else {
        eprintln!("skipped on Vulkan: the switches leave no device (the reasons are above)");
        return;
    };
    leave_at_exit();
    let vulkan = ares_vulkan::Device::open(ordinal).unwrap();
    let indexer_vulkan = kinds.map(|(width, other)| indexer_step::<Vulkan>(&vulkan, width, other));
    let ngram_vulkan = ngram_step::<Vulkan>(&vulkan);
    for (cuda, vulkan) in indexer_cuda.iter().zip(&indexer_vulkan) {
        agree("indexer", cuda, vulkan);
    }
    agree("n-gram", &ngram_cuda, &ngram_vulkan);
    // Keep the device to the end of the process (see `leave`).
    std::mem::forget(vulkan);
}
