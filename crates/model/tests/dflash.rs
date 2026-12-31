//! The DFlash drafter: its loader on the real files, and its pass on a device
//! against the CPU reference.
//!
//! The files: `ARES_TEST_DFLASH_27B` (Qwen3.8-27B-DFlash2), `ARES_TEST_DFLASH_FLASHNEXT`
//! (Qwen3.8-Flash-Next-DFlash2), `ARES_TEST_DFLASH_QWEN4_35B` (RadixArk's Qwen4-35B-A3B-Dflash2,
//! converted by `tools/dflash-gguf.py`), `ARES_TEST_DFLASH_GLIMMER` (Muse Glimmer's drafter, a
//! block of 16 on BF16 and Q4_K matrices) and `ARES_TEST_DSPARK_27B` (the 27B's DSpark
//! drafter, which the DFlash kind refuses). A test skips the files that are not
//! named. The device test needs `ARES_TEST_CUDA=1` (`ARES_TEST_DEVICE` names the
//! device, default 0); its taps, embedding rows and head are random, so it
//! compares the drafter with the reference and nothing else: the reference
//! rounds its activations as the device's weight kernels do, and the rest is
//! the order of sums and the ring's f16.

use std::path::PathBuf;

use ares_core::{GgmlType, Ledger};
use ares_gguf::Gguf;
use ares_gpu::{
    Cuda, Device as _, DeviceBuffer as _, DevicePtr, Gpu, Kernels as _, PrefillPath, Stream as _,
    Vulkan, WeightLayout,
};
use ares_model::dflash::{
    Cells, Config, Drafter, DrafterSetup, Error, PassSeq, Reference, Tap, TapChoice, TapSource,
    Weights,
};

mod common;

/// `values` in a new buffer on `device`.
fn upload<B: Gpu>(device: &B::Device, values: &[f32]) -> B::DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = B::DeviceBuffer::new(device, bytes.len().max(64) as u64).unwrap();
    buffer.write(0, &bytes).unwrap();
    buffer
}

fn file(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os(name).map(PathBuf::from);
    if path.is_none() {
        eprintln!("skipped: set {name} to run this test on that file");
    }
    path
}

/// Normal numbers from a seed (xorshift and Box-Muller).
struct Normal(u64);

impl Normal {
    fn next(&mut self) -> f32 {
        let mut u = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

#[test]
fn a_block_count_past_the_architectural_bound_is_refused() {
    let dir = common::TempDir::new("dflash-blocks");
    // One past the architectural bound of 4096.
    let bytes = common::dflash::with_block_count(4097).build();
    let gguf = Gguf::open(dir.file("blocks.gguf", &bytes)).unwrap();
    let e = Config::from_gguf(&gguf).unwrap_err();
    assert!(
        matches!(&e, Error::File(ares_model::files::FileError::BadKey { key, .. }) if key == "dflash.block_count"),
        "{e}"
    );
}

/// The pass gives the selector the head's logits as they are, so a drafter whose file names a
/// scale or a soft cap for them (llama.cpp's keys) is refused, and the refusal says which.
#[test]
fn a_drafter_with_a_scale_or_cap_of_its_logits_is_refused_by_name() {
    let dir = common::TempDir::new("dflash-logits");
    for (key, what) in [
        ("dflash.logit_scale", "a scale of the logits"),
        ("dflash.final_logit_softcapping", "a soft cap of the logits"),
    ] {
        let bytes = common::dflash::small(false).f32(key, 0.5).build();
        let gguf = Gguf::open(dir.file("scaled.gguf", &bytes)).unwrap();
        let e = Config::from_gguf(&gguf).unwrap_err();
        assert!(matches!(e, Error::Variant { .. }), "{e}");
        assert!(e.to_string().contains(&format!("{what} ({key})")), "{e}");
    }
}

/// llama.cpp's converter writes keys that change nothing: a scale of 1 and the rotary embedding of
/// a whole head. Such a file loads; a rotary embedding of a part of a head is refused.
#[test]
fn keys_that_change_nothing_are_taken() {
    let dir = common::TempDir::new("dflash-neutral");
    let load = |rotary: u32| {
        let bytes = common::dflash::small(false)
            .f32("dflash.logit_scale", 1.0)
            .u32("dflash.rope.dimension_count", rotary)
            .build();
        let gguf = Gguf::open(dir.file(&format!("rotary-{rotary}.gguf"), &bytes)).unwrap();
        Config::from_gguf(&gguf)
    };
    assert_eq!(load(64).unwrap().head_dim, 64);
    let e = load(32).unwrap_err();
    assert!(matches!(e, Error::Variant { .. }), "{e}");
    assert!(e.to_string().contains("a part of a head"), "{e}");
}

#[test]
fn the_drafter_files_load_and_other_variants_are_refused_by_name() {
    if let Some(path) = file("ARES_TEST_DFLASH_27B") {
        let gguf = Gguf::open(&path).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!(
            (c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.head_dim),
            (5, 5120, 17408, 32, 8, 128)
        );
        assert_eq!(
            (c.block, c.top_k, c.selector_rank, c.conv_kernel, c.conv_group),
            (8, 16, 256, 2, 16)
        );
        assert_eq!(c.target_layers, [6, 20, 34, 48, 62]);
        assert_eq!((c.window, c.mask_token, c.n_vocab), (2048, 248070, 248320));
        assert_eq!((c.rope_base, c.causal), (1e7, false));
        let w = Weights::load(&gguf, &c).unwrap();
        println!("27B drafter: {:.0} MiB of weights", w.bytes() as f64 / (1 << 20) as f64);
        c.fits(5120, 64, 248320).unwrap();
        assert!(matches!(c.fits(2560, 48, 248320), Err(Error::Target { .. })));
    }
    if let Some(path) = file("ARES_TEST_DFLASH_FLASHNEXT") {
        let gguf = Gguf::open(&path).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv), (5, 2560, 7680, 32, 8));
        assert_eq!(c.target_layers, [6, 16, 26, 36, 46]);
        assert_eq!((c.block, c.mask_token, c.rope_base, c.causal), (8, 248077, 1e4, false));
        let w = Weights::load(&gguf, &c).unwrap();
        println!("Flash-Next drafter: {:.0} MiB of weights", w.bytes() as f64 / (1 << 20) as f64);
        c.fits(2560, 48, 248320).unwrap();
    }
    if let Some(path) = file("ARES_TEST_DFLASH_QWEN4_35B") {
        let gguf = Gguf::open(&path).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!(
            (c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.head_dim),
            (5, 2048, 6144, 16, 2, 128)
        );
        assert_eq!(
            (c.block, c.top_k, c.selector_rank, c.conv_kernel, c.conv_group),
            (8, 16, 256, 2, 16)
        );
        // RadixArk's layers 19 to 35 are the outputs of those layers: the inputs of the next.
        assert_eq!(c.target_layers, [20, 24, 28, 32, 36]);
        assert_eq!((c.window, c.mask_token, c.n_vocab), (2048, 248077, 248320));
        assert_eq!((c.rope_base, c.causal), (1e7, true));
        let w = Weights::load(&gguf, &c).unwrap();
        println!("Qwen4-35B drafter: {:.0} MiB of weights", w.bytes() as f64 / (1 << 20) as f64);
        c.fits(2048, 40, 248320).unwrap();
    }
    if let Some(path) = file("ARES_TEST_DSPARK_27B") {
        let gguf = Gguf::open(&path).unwrap();
        match Config::from_gguf(&gguf) {
            Err(Error::Variant { what }) => {
                println!("DSpark refused: {what}");
                assert!(what.contains("DSpark"), "{what}");
            }
            other => panic!("the DSpark drafter was not refused as a variant: {other:?}"),
        }
    }
}

/// The file's `dflash.target_feature_tap` names the tap, refused by name where unknown; without
/// it the target chooses: Qwen4-35B-A3B reads the mixed attention input, every other model the
/// residual, and a dense target refuses an attention input from a file.
#[test]
fn the_target_feature_tap_is_read_and_chosen_by_the_target() {
    use ares_model::qwen4exp::synthetic::{Shape as Made, Synthetic};

    let dir = common::TempDir::new("dflash-tap");
    let file = |key: Option<&str>| -> Vec<u8> {
        let mut builder = common::dflash::small(false);
        if let Some(key) = key {
            builder = builder.str("dflash.target_feature_tap", key);
        }
        builder.build()
    };
    for (key, want) in [
        (None, None),
        (Some("layer_input"), Some(Tap::LayerInput)),
        (Some("attn_input"), Some(Tap::AttentionInput)),
    ] {
        let name = format!("tap-{}.gguf", key.unwrap_or("none"));
        let gguf = Gguf::open(dir.file(&name, &file(key))).unwrap();
        assert_eq!(Config::from_gguf(&gguf).unwrap().tap, want, "{key:?}");
    }
    let gguf = Gguf::open(dir.file("tap-bad.gguf", &file(Some("hidden_state")))).unwrap();
    let e = Config::from_gguf(&gguf).unwrap_err();
    assert!(
        matches!(
            &e,
            Error::File(ares_model::files::FileError::BadKey { key, .. })
                if key == "dflash.target_feature_tap"
        ),
        "{e}"
    );
    assert!(e.to_string().contains("hidden_state"), "{e}");

    let shape_of = |name: &str, made: Made| -> (usize, bool) {
        let synthetic = Synthetic { shape: made, ..Synthetic::small(1) };
        let gguf = Gguf::open(dir.file(name, &synthetic.bytes())).unwrap();
        let config = ares_model::qwen4exp::Config::from_gguf(&gguf).unwrap();
        (config.n_ctx, !config.is_dense())
    };
    let qwen4_35b = shape_of("qwen4-35b.gguf", Made { n_ctx: 1_048_576, ..Made::small() });
    let flash_next = shape_of("flash-next.gguf", Made { n_ctx: 262_144, ..Made::small() });
    let dense = shape_of("dense.gguf", Made::small_dense());

    let config = |key: Option<&str>| -> Config {
        let gguf = Gguf::open(dir.file(&format!("for-{}.gguf", key.unwrap_or("none")), &file(key)))
            .unwrap();
        Config::from_gguf(&gguf).unwrap()
    };
    let plain = config(None);
    assert_eq!(
        plain.tap_for(qwen4_35b.0, qwen4_35b.1).unwrap(),
        TapChoice { tap: Tap::AttentionInput, source: TapSource::Model }
    );
    assert_eq!(
        plain.tap_for(flash_next.0, flash_next.1).unwrap(),
        TapChoice { tap: Tap::LayerInput, source: TapSource::Model }
    );
    assert_eq!(
        plain.tap_for(dense.0, dense.1).unwrap(),
        TapChoice { tap: Tap::LayerInput, source: TapSource::Model }
    );
    let layer_input = config(Some("layer_input"));
    assert_eq!(
        layer_input.tap_for(qwen4_35b.0, qwen4_35b.1).unwrap(),
        TapChoice { tap: Tap::LayerInput, source: TapSource::File }
    );
    let attention_input = config(Some("attn_input"));
    assert_eq!(
        attention_input.tap_for(qwen4_35b.0, qwen4_35b.1).unwrap(),
        TapChoice { tap: Tap::AttentionInput, source: TapSource::File }
    );
    let e = attention_input.tap_for(dense.0, dense.1).unwrap_err();
    assert!(matches!(e, Error::Target { .. }), "{e}");
    let said = e.to_string();
    assert!(said.contains("dense") && said.contains("attn_input"), "{said}");
}

/// A drafter whose file says `attention.causal` is read so, and in its pass a row of the block
/// attends only the rows up to its own: the first row's hidden state is the same whatever the
/// mask token's row is. A drafter that is not causal lets every row see every row of the block.
#[test]
fn a_causal_drafter_attends_only_the_rows_of_the_block_up_to_its_own() {
    let dir = common::TempDir::new("dflash-causal");
    for causal in [false, true] {
        let bytes = common::dflash::small(causal).build();
        let gguf = Gguf::open(dir.file(&format!("causal-{causal}.gguf"), &bytes)).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!(c.causal, causal);
        let reference = Reference::new(c.clone(), Weights::load(&gguf, &c).unwrap());
        let d = c.n_embd;
        let mut rng = Normal(0x00ca_05a1);
        const CONTEXT: u32 = 10;
        let mut cells = Cells::default();
        let taps = rng.vec(CONTEXT as usize * c.tap_values(), 1.0);
        reference.inject(&mut cells, &taps, &(0..CONTEXT).collect::<Vec<_>>());
        let anchor = rng.vec(d, 0.5);
        let masks = [rng.vec(d, 0.5), rng.vec(d, 0.5)];
        // A head of as many columns as the vocabulary: the first values of each row.
        let vocab = common::dflash::VOCAB as usize;
        let head = |h: &[f32]| -> Vec<f32> {
            h.chunks_exact(d).flat_map(|row| row[..vocab].to_vec()).collect()
        };
        let [a, b] = masks.map(|mask| {
            reference.pass(&cells, 0, CONTEXT, 5, (&anchor, &mask), &head, None).hidden
        });
        assert_eq!(a[..d] == b[..d], causal, "the first row with causal = {causal}");
        assert_ne!(a[d..], b[d..], "the mask rows see the mask token's row");
    }
}

/// Ares's reference on a drafter converted by `tools/dflash-gguf.py` computes what SGLang
/// computes on the safetensors it was made from: `ARES_TEST_DFLASH_QWEN4_35B` (the file, BF16)
/// and `ARES_TEST_DFLASH_SGLANG` (the directory `tools/dflash-sglang-ref.py` wrote from the same
/// drafter: the inputs and SGLang's results). The same candidates in the same order and the
/// same walk; the hidden states and the selector's scores to the order of sums.
#[test]
fn the_reference_computes_what_sglang_computes() {
    let (Some(path), Some(work)) =
        (file("ARES_TEST_DFLASH_QWEN4_35B"), file("ARES_TEST_DFLASH_SGLANG"))
    else {
        return;
    };
    let read = |name: &str| std::fs::read(work.join(name)).unwrap();
    let words = |name: &str| -> Vec<u32> {
        read(name).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
    };
    let floats = |name: &str| common::helpers::floats(&read(name));
    let gguf = Gguf::open(&path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let reference = Reference::new(c.clone(), Weights::load(&gguf, &c).unwrap());
    let d = c.n_embd;
    let [context, newest] = words("shape.u32")[..] else { panic!("shape.u32 is two values") };
    let head = floats("head.f32");
    let mut cells = Cells::default();
    reference.inject(&mut cells, &floats("taps.f32"), &(0..context).collect::<Vec<_>>());
    let head_of = |h: &[f32]| -> Vec<f32> {
        h.chunks_exact(d)
            .flat_map(|row| {
                head.chunks_exact(d).map(move |w| w.iter().zip(row).map(|(a, b)| a * b).sum())
            })
            .collect()
    };
    let (anchor, mask) = (floats("anchor.f32"), floats("mask.f32"));
    let lattice = reference.pass(&cells, 0, context, newest, (&anchor, &mask), &head_of, None);
    let tokens: Vec<u32> = lattice.tokens.concat();
    assert_eq!(tokens, words("tokens.u32"), "the candidates");
    let chain: Vec<u32> = lattice.chain().iter().map(|(t, _)| *t).collect();
    assert_eq!(chain, words("chain.u32"), "the walk");
    let scores: Vec<f32> = lattice.scores.concat().concat();
    let (hidden_off, scores_off) = (
        common::helpers::rel_l2(&lattice.hidden, &floats("hidden.f32")),
        common::helpers::rel_l2(&scores, &floats("scores.f32")),
    );
    println!("off SGLang: hidden states {hidden_off:.1e}, scores {scores_off:.1e}");
    assert!(hidden_off < 1e-4 && scores_off < 1e-4, "{hidden_off:e} {scores_off:e}");
}

/// The share of `a`'s values that `b` has, over each position's candidates.
fn overlap(a: &[u32], b: &[u32]) -> usize {
    a.iter().filter(|t| b.contains(t)).count()
}

fn read_f32<B: Gpu>(buf: &B::DeviceBuffer, at: u64, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buf.read(at, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The reference with its activations rounded where the device's weight kernels round them: for
/// quantized matrices, which multiply f16 activations in the device layout and 8-bit ones in the
/// file's; a drafter of float matrices (BF16) alone takes them as they are.
fn like_the_device(reference: Reference<'_>, layout: WeightLayout) -> Reference<'_> {
    if reference.w.layers[0].q.ty().is_quantized() { reference.rounding(layout) } else { reference }
}

/// One drafter on the device against the reference: a prompt of 50 rows, a
/// window of 8 rows of which 3 are accepted (the 5 rejected cells stay in the
/// ring and must not be read), and a pass after it.
fn device_against_reference<B: Gpu>(path: &PathBuf, device: &B::Device) {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let (d, taps) = (c.n_embd, c.target_layers.len());
    let mut rng = Normal(0x5eed_d1a5);
    // The context: rows 0..50, then the window 50..58, of which 50..53 stay.
    const PROMPT: usize = 50;
    const WINDOW: usize = 8;
    const KEPT: usize = 3;
    let tap_rows: Vec<Vec<f32>> = (0..PROMPT + WINDOW).map(|_| rng.vec(taps * d, 1.0)).collect();
    let anchor = rng.vec(d, 0.02);
    let mask = rng.vec(d, 0.02);
    const HEAD: usize = 4096;
    let head = rng.vec(HEAD * d, 4.0 / (d as f32).sqrt());
    let head_of = |h: &[f32]| -> Vec<f32> {
        h.chunks_exact(d)
            .flat_map(|row| {
                head.chunks_exact(d)
                    .map(move |w| w.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect()
    };
    let newest = 1234u32;
    let position = (PROMPT + KEPT) as u32;

    // The reference: the kept rows only, its activations rounded as the
    // device's weight kernels round them (the exact one differs from both by
    // that rounding, which grows over the five layers).
    let kernels = B::Kernels::load(device).unwrap();
    let q = &w.layers[0].q;
    let layout = kernels.layout_for(q.ty(), q.cols() as u32);
    let reference = like_the_device(Reference::new(c.clone(), w.clone()), layout);
    let mut cells = Cells::default();
    let kept: Vec<f32> = tap_rows[..PROMPT + KEPT].concat();
    let positions: Vec<u32> = (0..(PROMPT + KEPT) as u32).collect();
    reference.inject(&mut cells, &kept, &positions);
    let lattice = reference.pass(&cells, 0, position, newest, (&anchor, &mask), &head_of, None);
    let chain = lattice.chain();

    // The device: every row, the rejected ones included.
    let stream = B::Stream::new(device).unwrap();
    let mut ledger = Ledger::new("test", device.mem_info().unwrap().0);
    let setup = DrafterSetup {
        max_slots: 2,
        max_rows: 64,
        window_rows: WINDOW as u32,
        head_rows: HEAD as u32,
        trees: true,
    };
    let mut drafter: Drafter<B> =
        Drafter::open(&c, &w, device, &kernels, &mut ledger, setup, mask.clone()).unwrap();
    for (from, rows) in [(0, PROMPT), (PROMPT, WINDOW)] {
        let step: Vec<(u32, u32)> = (from..from + rows).map(|p| (0, p as u32)).collect();
        drafter.begin_step(&stream, &step).unwrap();
        let mut held = Vec::new();
        for t in 0..taps {
            let values: Vec<f32> = (from..from + rows)
                .flat_map(|p| tap_rows[p][t * d..(t + 1) * d].to_vec())
                .collect();
            let buf = upload::<B>(device, &values);
            drafter.tap(&kernels, &stream, t, buf.ptr(), 1, 0, d as u32, 0, rows as u32).unwrap();
            held.push(buf);
        }
        drafter.inject(&kernels, &stream).unwrap();
        stream.synchronize().unwrap();
        drop(held);
    }
    // The ring against the reference's cells: the keys and values of the
    // first layer at a few positions (the inject alone: the fusion, its norm,
    // a product, the per-head norm and the rotary turn).
    {
        let (ring, at, bytes) = drafter.ring_of(0, 0);
        let kv = c.n_head_kv * c.head_dim;
        let mut raw = vec![0u8; bytes as usize * 2];
        ring.read(at, &mut raw).unwrap();
        let half =
            |i: usize| ares_quant::f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        let ring_cells = drafter.ring_cells() as usize;
        let (mut err, mut norm) = (0f32, 0f32);
        for p in [0usize, 17, 49, 52] {
            let (k, v) = &cells.layers[0][&(p as u32)];
            for i in 0..kv {
                let (dk, dv) = (half(p * kv + i), half(ring_cells * kv + p * kv + i));
                err += (dk - k[i]).powi(2) + (dv - v[i]).powi(2);
                norm += k[i].powi(2) + v[i].powi(2);
            }
        }
        println!("{}: ring off by {:.4} (rms, relative)", path.display(), (err / norm).sqrt());
        assert!((err / norm).sqrt() < 0.01, "the ring's cells are off by {}", (err / norm).sqrt());
    }
    let seqs = [PassSeq {
        slot: 0,
        position,
        newest,
        record_row: u32::MAX,
        wanted: c.drafts() as u32,
        place: 0,
    }];
    let embed = |token: u32| {
        assert_eq!(token, newest);
        anchor.clone()
    };
    // The pass after its first layer and after two: the conv, attention and
    // feed-forward parts on their own, before rounding differences grow.
    for layers in [1, 2] {
        let mut part = like_the_device(Reference::new(c.clone(), w.clone()), layout);
        part.layers = layers;
        let want = part.pass(&cells, 0, position, newest, (&anchor, &mask), &head_of, None);
        drafter.run_layers(layers);
        drafter.pass_layers(&kernels, &stream, &seqs, &embed).unwrap();
        stream.synchronize().unwrap();
        let (scratch, _, h_off, _) = drafter.lattice();
        let h = read_f32::<B>(scratch, h_off, c.drafts() * d);
        let want = &want.hidden[d..];
        let err: f32 = h.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm: f32 = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("{}: after {layers} layers off by {:.5}", path.display(), err / norm);
        if layers == 1 {
            // How far what is attended may be apart. The device layout's weights are f16 with their
            // scale and minimum rounded to f16 first (`S * code + C`), which the reference does not
            // do: q, k and v measure 0.0006 to 0.00095 against it and keep their bounds, the
            // softmax carries that error into the attention, which measures up to 0.0033 (the 35B
            // drafter). In the file's layout the prompt's rows went into the ring through the
            // type's tile kernel: where that rounds the activations to f16 and not to int8 as the
            // reference does, what is attended is as far apart as a layer may be.
            let ty = q.ty();
            let alike = !ty.is_quantized() || kernels.has_prefill_path(ty, PrefillPath::Int8);
            let most = match layout {
                WeightLayout::Device => (4e-3, 1e-2),
                WeightLayout::File if alike => (2e-3, 1e-2),
                WeightLayout::File => (0.03, 0.03),
            };
            layer_zero(&c, &w, &cells, position, (&anchor, &mask), &drafter, layout, most);
        }
        // A difference of one unit in a rounded activation where the inputs
        // differ by the order of sums grows through the products of a layer.
        assert!(err / norm < 0.03 * layers as f32, "after {layers} layers off by {}", err / norm);
    }
    drafter.run_layers(c.n_layer);
    let (h_at, rows) = drafter.pass_layers(&kernels, &stream, &seqs, &embed).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(rows as usize, c.drafts());
    let (_, lattice_at, h_off, logits_at) = drafter.lattice();
    let scratch = drafter.lattice().0;
    assert_eq!(scratch.ptr().offset(h_off), h_at);
    let h = read_f32::<B>(scratch, h_off, rows as usize * d);
    // The final hidden states, against the reference's rows 1 .. block.
    let want = &lattice.hidden[d..];
    let err: f32 = h.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
    let norm: f32 = want.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("{}: hidden states off by {:.4} (rms, relative)", path.display(), err / norm);
    assert!(err / norm < 0.1, "the hidden states are off by {}", err / norm);

    // The candidates and the walk from the device's own hidden states.
    let logits = head_of(&h);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    scratch.write(logits_at, &bytes).unwrap();
    let drafts = B::DeviceBuffer::new(device, 64).unwrap();
    drafter.pass_select(&kernels, &stream, DevicePtr::NULL, DevicePtr::NULL, drafts.ptr()).unwrap();
    stream.synchronize().unwrap();
    let k = c.top_k;
    let stride = k + k * k;
    let scratch = drafter.lattice().0;
    let got = read_f32::<B>(scratch, lattice_at, c.drafts() * stride);
    let mut drafted = vec![0u8; c.drafts() * 4];
    drafts.read(0, &mut drafted).unwrap();
    let drafted: Vec<u32> =
        drafted.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    // The drafts are the reference's up to the first that is not; that one must be a near tie of
    // the reference's walk (at least half the share of the reference's pick in the softmax of its
    // row), and after it the walks follow other predecessors.
    let mut parted = None;
    let mut before = 0;
    // The best-first tree from the device's own lattice: best-first order, every
    // parent before its children, path chances never rising, and the chain's first
    // pick is its first root child.
    let tree: Vec<ares_cuda::DflashTreeNode> =
        (0..c.drafts() as u32).map(|i| drafter.tree_node(i).expect("a tree node")).collect();
    assert_eq!(tree[0].parent, -1);
    assert_eq!(tree[0].depth, 1);
    for (i, node) in tree.iter().enumerate() {
        assert!(node.chance > 0.0 && node.chance <= 1.0, "node {i}: {node:?}");
        let candidates: Vec<u32> =
            got[(node.depth as usize - 1) * stride..][0..k].iter().map(|t| *t as u32).collect();
        assert!(candidates.contains(&node.token), "node {i}: {node:?} not a candidate");
        if node.parent >= 0 {
            let parent = &tree[node.parent as usize];
            assert!((node.parent as usize) < i, "node {i}: parent {} after it", node.parent);
            assert_eq!(node.depth, parent.depth + 1, "node {i}: depth");
            assert!(node.chance <= parent.chance * 1.0001, "node {i}: chance rose");
        } else {
            assert_eq!(node.depth, 1, "node {i}: a later root child");
        }
        if i > 0 {
            assert!(node.chance <= tree[i - 1].chance * 1.0001, "node {i}: not best first");
        }
    }
    // The CPU reference grows the same tree from the device's own lattice
    // (f64 against the device's f32): same nodes, parents, depths and
    // chances within a tolerance.
    let vals = read_f32::<B>(scratch, drafter.selection_vals(), c.drafts() * k);
    let mut dev_lattice = ares_model::dflash::Lattice {
        tokens: Vec::new(),
        unary: Vec::new(),
        scores: Vec::new(),
        hidden: h.clone(),
    };
    for j in 0..c.drafts() {
        let row = &got[j * stride..(j + 1) * stride];
        dev_lattice.tokens.push((0..k).map(|c| row[c] as u32).collect());
        dev_lattice.unary.push(vals[j * k..(j + 1) * k].to_vec());
        dev_lattice
            .scores
            .push((0..k).map(|pred| row[k + pred * k..k + (pred + 1) * k].to_vec()).collect());
    }
    let cpu = dev_lattice.tree(c.drafts());
    assert_eq!(cpu.nodes.len(), tree.len(), "the CPU tree has another node count");
    for (i, (cpu, dev)) in cpu.nodes.iter().zip(&tree).enumerate() {
        assert_eq!(cpu.token, dev.token, "node {i}: token");
        assert_eq!(cpu.parent.map_or(-1, |p| p as i32), dev.parent, "node {i}: parent");
        assert_eq!(cpu.depth, dev.depth, "node {i}: depth");
        let want = cpu.chance as f32;
        assert!(
            (want - dev.chance).abs() <= 1e-4 + 1e-3 * want,
            "node {i}: chance {want} against {}",
            dev.chance
        );
    }
    for j in 0..c.drafts() {
        let tokens: Vec<u32> = got[j * stride..j * stride + k].iter().map(|t| *t as u32).collect();
        let shared = overlap(&tokens, &lattice.tokens[j]);
        println!(
            "position {}: {shared} of {k} candidates shared; draft {} (p {:.3}), reference {} (p {:.3})",
            j + 1,
            drafted[j],
            drafter.prob(j as u32),
            chain[j].0,
            chain[j].1
        );
        assert!(shared + 3 >= k, "position {}: {tokens:?} against {:?}", j + 1, lattice.tokens[j]);
        if parted.is_some() {
            continue;
        }
        let row = &lattice.scores[j][before];
        let index = |t: u32| lattice.tokens[j].iter().position(|c| *c == t);
        if drafted[j] != chain[j].0 {
            let at = index(drafted[j]).expect("the device's draft is a candidate of the reference");
            let best = index(chain[j].0).unwrap();
            let share = (row[at] - row[best]).exp();
            println!(
                "  parted at position {}: the device's draft has {share:.3} of its pick",
                j + 1
            );
            assert!(share >= 0.5, "position {}: not a near tie ({share})", j + 1);
            parted = Some(j);
        }
        before = index(chain[j].0).unwrap();
    }

    // A window that takes only some of the drafts runs only those positions through the final
    // norm, the head, the candidates and the selector, and drafts what the pass of a whole block
    // drafts: its hidden rows and tokens to the bit, and the first nodes of the tree (their
    // places, tokens and depths). The shares and chances are the whole block's to a fraction of a
    // percent: a selector gate that is a BF16 matrix (Muse Glimmer's) multiplies up to 8 rows on
    // the decode kernels, whose activations are exact, and more on the tile kernels, whose
    // activations are rounded to f16, so a window of fewer than 9 positions has a gate that is
    // the closer to the reference where the whole block's 15 had the other.
    let full_probs: Vec<f32> = (0..c.drafts() as u32).map(|j| drafter.prob(j)).collect();
    let mut takes = vec![1, c.drafts() / 2, c.drafts() - 1];
    takes.retain(|t| (1..c.drafts()).contains(t));
    takes.dedup();
    for take in takes {
        let part = [PassSeq { wanted: take as u32, ..seqs[0] }];
        let (_, rows) = drafter.pass_layers(&kernels, &stream, &part, &embed).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(
            rows as usize,
            take,
            "{}: a pass of {take} drafts runs as many rows",
            name(path)
        );
        let scratch = drafter.lattice().0;
        let h_part = read_f32::<B>(scratch, h_off, take * d);
        assert!(h_part == h[..take * d], "{}: {take} hidden rows differ", name(path));
        scratch.write(logits_at, &bytes[..bytes.len() / c.drafts() * take]).unwrap();
        drafter
            .pass_select(&kernels, &stream, DevicePtr::NULL, DevicePtr::NULL, drafts.ptr())
            .unwrap();
        stream.synchronize().unwrap();
        let mut raw = vec![0u8; 64];
        drafts.read(0, &mut raw).unwrap();
        let words: Vec<u32> =
            raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        assert_eq!(words[..take], drafted[..take], "{}: drafts of {take} positions", name(path));
        let near = |got: f32, want: f32| (got - want).abs() <= 1e-2 * want.abs();
        let mut apart = 0f32;
        for j in 0..take as u32 {
            let (got, want) = (drafter.prob(j), full_probs[j as usize]);
            apart = apart.max((got - want).abs() / want);
            assert!(near(got, want), "{}: share {j} of {take} is {got}, whole {want}", name(path));
            let (node, whole) = (drafter.tree_node(j).unwrap(), tree[j as usize]);
            assert_eq!(
                (node.token, node.parent, node.depth),
                (whole.token, whole.parent, whole.depth),
                "{}: tree node {j} of {take}",
                name(path)
            );
            assert!(near(node.chance, whole.chance), "{}: chance of node {j}", name(path));
        }
        println!(
            "{}: {take} positions draft the first {take} of the whole block's; shares {apart:.1e} \
             apart at most",
            name(path)
        );
    }
}

/// A file's name, for the messages of a test over several.
fn name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

#[test]
fn the_drafter_on_the_device_drafts_what_the_reference_drafts() {
    if common::gpu::enabled() {
        let device = common::gpu::gpu().unwrap();
        for name in [
            "ARES_TEST_DFLASH_FLASHNEXT",
            "ARES_TEST_DFLASH_27B",
            "ARES_TEST_DFLASH_QWEN4_35B",
            "ARES_TEST_DFLASH_GLIMMER",
        ] {
            if let Some(path) = file(name) {
                device_against_reference::<Cuda>(&path, device);
            }
        }
    }
    if let Some(device) = common::gpu::vulkan() {
        for name in [
            "ARES_TEST_DFLASH_FLASHNEXT",
            "ARES_TEST_DFLASH_27B",
            "ARES_TEST_DFLASH_QWEN4_35B",
            "ARES_TEST_DFLASH_GLIMMER",
        ] {
            if let Some(path) = file(name) {
                device_against_reference::<Vulkan>(&path, device);
            }
        }
    }
}

/// The first layer of a pass step by step on the CPU (the reference's own
/// functions, activations rounded), against the device's buffers after a
/// pass of one layer: where a difference starts. `most` is how far the attention's output and
/// the feed-forward part's input, which read the ring, may be apart.
#[allow(clippy::too_many_arguments)]
fn layer_zero<B: Gpu>(
    c: &Config,
    w: &Weights<'_>,
    cells: &Cells,
    position: u32,
    rows: (&[f32], &[f32]),
    drafter: &Drafter<B>,
    layout: WeightLayout,
    most: (f32, f32),
) {
    use ares_model::dflash::reference::{conv, product, product_like_device, rms_norm, rope};
    let (d, b, hd) = (c.n_embd, c.block, c.head_dim);
    let lw = &w.layers[0];
    let rounds = w.layers[0].q.ty().is_quantized();
    let mul = |m, x: &[f32]| {
        if rounds { product_like_device(m, layout, x) } else { product(m, x) }
    };
    let mut x = rows.0.to_vec();
    for _ in 1..b {
        x.extend_from_slice(rows.1);
    }
    let mut xn = x.clone();
    rms_norm(&mut xn, &lw.attn_norm.values(), c.eps);
    let dynamic = mul(&lw.attn_conv_proj, &xn);
    let base = lw.attn_conv_base.values();
    let xc = conv(c, &xn, &dynamic, &base, 0);
    let mut q = mul(&lw.q, &xc);
    let mut k = mul(&lw.k, &xc);
    let v = mul(&lw.v, &xc);
    rms_norm(&mut q, &lw.q_norm.values(), c.eps);
    rms_norm(&mut k, &lw.k_norm.values(), c.eps);
    let (qd, kv) = (c.n_head * hd, c.n_head_kv * hd);
    for r in 0..b {
        rope(&mut q[r * qd..(r + 1) * qd], hd, position + r as u32, c.rope_base);
        rope(&mut k[r * kv..(r + 1) * kv], hd, position + r as u32, c.rope_base);
    }
    let (scratch, ..) = drafter.lattice();
    let report = |name: &str, want: &[f32], most: f32| {
        let at = drafter.pass_buffer(name).unwrap();
        let got = read_f32::<B>(scratch, at, want.len());
        let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
        let norm: f32 = want.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("  layer 0, {name}: off by {:.5}", err / norm);
        assert!(err / norm < most, "layer 0, {name}: off by {}", err / norm);
    };
    // Queries, keys and values: the norm, the convolution and the products;
    // attention: the ring's f16 cells; the input of the feed-forward part:
    // the attention's rounded output through a product and the convolution.
    report("q", &q, 1e-3);
    report("k", &k, 1e-3);
    report("v", &v, 1e-3);
    // Attention over the stored cells of layer 0 and the block.
    let group = c.n_head / c.n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut o = vec![0f32; b * qd];
    for r in 0..b {
        let p = position as i64 + r as i64;
        let lo = (p - c.window as i64 + 1).max(0) as u32;
        for h in 0..c.n_head {
            let kh = h / group;
            let qh = &q[r * qd + h * hd..r * qd + (h + 1) * hd];
            let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
            for at in lo..position {
                if let Some((kc, vc)) = cells.layers[0].get(&at) {
                    keys.push((&kc[kh * hd..(kh + 1) * hd], &vc[kh * hd..(kh + 1) * hd]));
                }
            }
            for j in 0..c.block_rows_seen(r) {
                let at = j * kv + kh * hd;
                keys.push((&k[at..at + hd], &v[at..at + hd]));
            }
            let s: Vec<f32> = keys
                .iter()
                .map(|(kc, _)| kc.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            for ((_, vc), e) in keys.iter().zip(&e) {
                for i in 0..hd {
                    o[r * qd + h * hd + i] += e / sum * vc[i];
                }
            }
        }
    }
    report("o", &o, most.0);
    let attn = mul(&lw.out, &o);
    let a = conv(c, &attn, &dynamic, &base, 1);
    let ffn_in: Vec<f32> = a.iter().zip(&x).map(|(a, x)| a + x).collect();
    report("ffn_in", &ffn_in, most.1);
    let _ = d;
}

/// The drafts of a pass of the made-up drafter for the sequences `seqs`, each of whose prompts
/// (`taps` rows of every tap, one row per position from 0) went into its ring: with `together`
/// every prompt in one step and every window in one pass, else a step and a pass per sequence.
/// Returns the drafts in the order of the windows, the final hidden rows of each window and the
/// nodes of its tree. Sequence `s` takes `wanted[s]` drafts: its drafts, rows and nodes are that
/// many, and the pass runs as many positions as the most any of its group takes.
fn drafts_of<B: Gpu>(
    device: &B::Device,
    path: &std::path::Path,
    taps: &[Vec<Vec<f32>>],
    together: bool,
    wanted: &[u32],
) -> Drafts {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let (d, n_taps, n) = (c.n_embd, c.target_layers.len(), taps.len());
    let kernels = B::Kernels::load(device).unwrap();
    let stream = B::Stream::new(device).unwrap();
    let mut ledger = Ledger::new("test", device.mem_info().unwrap().0);
    let head_rows = common::dflash::VOCAB as u32;
    let setup =
        DrafterSetup { max_slots: n as u32, max_rows: 256, window_rows: 4, head_rows, trees: true };
    let mut rng = Normal(0x0dd5_eed5);
    let mask = rng.vec(d, 0.02);
    let mut drafter: Drafter<B> =
        Drafter::open(&c, &w, device, &kernels, &mut ledger, setup, mask).unwrap();
    // A head of Q8_0 rows, one per token of the vocabulary.
    let values = rng.vec(head_rows as usize * d, 4.0 / (d as f32).sqrt());
    let ty = ares_core::GgmlType::Q8_0;
    let mut bytes = vec![0u8; ty.bytes_for(values.len() as u64).unwrap() as usize];
    ares_quant::quantize(ty, &values, &mut bytes).unwrap();
    let head = B::DeviceBuffer::new(device, bytes.len() as u64).unwrap();
    head.write(0, &bytes).unwrap();
    let range = ares_cuda::WeightRange::Any;
    let drafts = B::DeviceBuffer::new(device, (n * c.drafts() * 4) as u64).unwrap();
    // The newest token of each window, and its row of the embedding table.
    let newest = |s: usize| 10 + 7 * s as u32;
    let anchors: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(d, 0.02)).collect();
    let embed = |token: u32| anchors[((token - 10) / 7) as usize].clone();
    let groups: Vec<Vec<usize>> =
        if together { vec![(0..n).collect()] } else { (0..n).map(|s| vec![s]).collect() };
    let (mut out, mut hidden) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    let mut trees = vec![Vec::new(); n];
    for group in groups {
        // The prompts of the group in one step, row after row of each.
        let rows: Vec<(u32, u32)> = group
            .iter()
            .flat_map(|&s| (0..taps[s].len()).map(move |p| (s as u32, p as u32)))
            .collect();
        drafter.begin_step(&stream, &rows).unwrap();
        let mut held = Vec::new();
        for t in 0..n_taps {
            let values: Vec<f32> = group
                .iter()
                .flat_map(|&s| taps[s].iter().flat_map(move |row| row[t * d..(t + 1) * d].to_vec()))
                .collect();
            let buf = upload::<B>(device, &values);
            let all = rows.len() as u32;
            drafter.tap(&kernels, &stream, t, buf.ptr(), 1, 0, d as u32, 0, all).unwrap();
            held.push(buf);
        }
        drafter.inject(&kernels, &stream).unwrap();
        let per = c.drafts();
        let seqs: Vec<PassSeq> = group
            .iter()
            .enumerate()
            .map(|(i, &s)| PassSeq {
                slot: s as u32,
                position: taps[s].len() as u32,
                newest: newest(s),
                record_row: u32::MAX,
                wanted: wanted[s],
                place: (i * per) as u32,
            })
            .collect();
        let positions = group.iter().map(|&s| wanted[s] as usize).max().unwrap();
        let (h, rows) = drafter.pass_layers(&kernels, &stream, &seqs, &embed).unwrap();
        assert_eq!(rows as usize, group.len() * positions, "a pass runs the positions it takes");
        drafter.head_product(&kernels, &stream, ty, range, head.ptr(), h, rows).unwrap();
        stream.synchronize().unwrap();
        let (scratch, _, h_off, _) = drafter.lattice();
        let hidden_rows = read_f32::<B>(scratch, h_off, rows as usize * d);
        drafter
            .pass_select(&kernels, &stream, DevicePtr::NULL, DevicePtr::NULL, drafts.ptr())
            .unwrap();
        stream.synchronize().unwrap();
        drop(held);
        let mut raw = vec![0u8; group.len() * per * 4];
        drafts.read(0, &mut raw).unwrap();
        let words: Vec<u32> =
            raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        for (i, &s) in group.iter().enumerate() {
            let take = wanted[s] as usize;
            out[s] = words[i * per..i * per + take].to_vec();
            hidden[s] = hidden_rows[i * positions * d..(i * positions + take) * d].to_vec();
            let tree: Vec<_> = (i * per..i * per + take)
                .map(|p| drafter.tree_node(p as u32).expect("a tree node"))
                .collect();
            for (j, node) in tree.iter().enumerate() {
                assert!((-1..j as i32).contains(&node.parent), "sequence {s} node {j}: {node:?}");
                assert!(node.depth >= 1 && node.chance > 0.0 && node.chance <= 1.0);
            }
            for j in 1..tree.len() {
                assert!(tree[j].chance <= tree[j - 1].chance * 1.0001, "sequence {s}: best first");
            }
            trees[s] = tree;
        }
    }
    (out, hidden, trees)
}

/// What [`drafts_of`] returns: per sequence its drafts, its final hidden rows and its tree.
type Drafts = (Vec<Vec<u32>>, Vec<Vec<f32>>, Vec<Vec<ares_cuda::DflashTreeNode>>);

/// The drafter drafts for several sequences at once (`--parallel`): their prompts go into
/// their rings in one step and their windows through one pass, whose rows are every window's
/// one after the other, and each window drafts what it drafts alone. Its hidden rows are those
/// alone to the bit while the pass has at most `MAX_BATCH` rows, whose products run on the
/// decode kernels as a window's alone do. A wider pass multiplies on the tile kernels, whose
/// sums run in another order: a difference below a float's last bit can turn the rounding of
/// an activation to 8 bits, which moves the next product by a step of the 8 bits (2026-12-16,
/// four windows of three rows: 1e-6 apart in three windows, 4.3e-3 at the most in the fourth).
/// There the rows are asked to be within a percent of their size, as the device's rows are of
/// the reference's (`device_against_reference`), and within the reference test's 3 % a layer
/// where the type's tile kernel rounds the activations to f16 (Vulkan's for Q8_0). Two and four
/// sequences of different lengths, the made-up drafter with heads the kernels take.
#[test]
fn several_sequences_in_one_pass_draft_what_each_drafts_alone() {
    if common::gpu::enabled() {
        several_sequences_on::<Cuda>(common::gpu::gpu().unwrap());
    }
    if let Some(device) = common::gpu::vulkan() {
        several_sequences_on::<Vulkan>(device);
    }
}

fn several_sequences_on<B: Gpu>(device: &B::Device) {
    let dir = common::TempDir::new("dflash-several");
    let path = dir.file("small.gguf", &common::dflash::on_device(false).build());
    let c = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    // Above 8 rows the products take the tile kernels. Where the made-up drafter's type (Q8_0)
    // has an int8 one (CUDA), they round the activations as the decode kernels do; where it has
    // the f16 one alone (Vulkan, whose int8 tile kernel is Q4_K's), the two round otherwise, as
    // far apart as the int8 rounding of a layer (the 3 % the reference test allows a layer).
    let kernels = B::Kernels::load(device).unwrap();
    let rounded_alike = kernels.has_prefill_path(GgmlType::Q8_0, PrefillPath::Int8);
    let wide_bound = if rounded_alike { 0.01 } else { 0.03 * c.n_layer as f32 };
    let mut rng = Normal(0x5e9_5eed);
    for n in [2usize, 4] {
        let taps: Vec<Vec<Vec<f32>>> = (0..n)
            .map(|s| (0..20 + 7 * s).map(|_| rng.vec(c.tap_values(), 1.0)).collect())
            .collect();
        let all = vec![c.drafts() as u32; n];
        let (alone, alone_h, _) = drafts_of::<B>(device, &path, &taps, false, &all);
        let (together, together_h, _) = drafts_of::<B>(device, &path, &taps, true, &all);
        for s in 0..n {
            let pairs = || alone_h[s].iter().zip(&together_h[s]);
            let off = pairs().map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let err: f32 = pairs().map(|(a, b)| (a - b) * (a - b)).sum();
            let norm: f32 = alone_h[s].iter().map(|a| a * a).sum();
            let share = (err / norm).sqrt();
            println!(
                "{n} sequences, sequence {s}: drafts {:?} alone, {:?} together; hidden rows \
                      apart by {off} at the most, {share} of their size",
                alone[s], together[s]
            );
            assert_eq!(alone[s], together[s], "{n} sequences: sequence {s} drafts otherwise");
            if n * c.drafts() <= ares_gpu::MAX_BATCH as usize {
                assert_eq!(off, 0.0, "{n} sequences: sequence {s}'s hidden rows differ by {off}");
            } else {
                assert!(
                    share < wide_bound,
                    "{n} sequences: sequence {s}'s hidden rows are {share} off (within {wide_bound})"
                );
            }
        }
    }
}

/// A window takes only the positions it wants: the final norm, the head, the candidates and the
/// selector of a pass run for the most drafts any window of the pass takes, not for a whole
/// block, and every window drafts what it drafts in a pass of whole blocks, to the bit: its
/// first `wanted` drafts, their hidden rows and the nodes of its best-first tree (which reads a
/// position per level of depth). The made-up drafter, two and four sequences that want one,
/// two and a block's drafts each, in one pass against each in a pass of whole blocks.
#[test]
fn a_window_takes_only_the_positions_it_wants() {
    if common::gpu::enabled() {
        a_window_takes_on::<Cuda>(common::gpu::gpu().unwrap());
    }
    if let Some(device) = common::gpu::vulkan() {
        a_window_takes_on::<Vulkan>(device);
    }
}

fn a_window_takes_on<B: Gpu>(device: &B::Device) {
    let dir = common::TempDir::new("dflash-wanted");
    let path = dir.file("small.gguf", &common::dflash::on_device(false).build());
    let c = Config::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    assert!(c.drafts() >= 3, "the test wants a block of at least three drafts");
    let mut rng = Normal(0x7a1_5eed);
    for wanted in [vec![1u32, 3], vec![2, 1, 2, 1], vec![1, 1], vec![3, 3]] {
        let n = wanted.len();
        let taps: Vec<Vec<Vec<f32>>> = (0..n)
            .map(|s| (0..20 + 7 * s).map(|_| rng.vec(c.tap_values(), 1.0)).collect())
            .collect();
        let all = vec![c.drafts() as u32; n];
        let (whole, whole_h, whole_trees) = drafts_of::<B>(device, &path, &taps, false, &all);
        let (part, part_h, part_trees) = drafts_of::<B>(device, &path, &taps, true, &wanted);
        let (lone, lone_h, lone_trees) = drafts_of::<B>(device, &path, &taps, false, &wanted);
        for s in 0..n {
            let take = wanted[s] as usize;
            println!(
                "{wanted:?}, sequence {s}: drafts {:?} of a pass of whole blocks, {:?} together, {:?} alone",
                &whole[s][..take],
                part[s],
                lone[s]
            );
            for (what, drafts, hidden, tree) in
                [("together", &part, &part_h, &part_trees), ("alone", &lone, &lone_h, &lone_trees)]
            {
                assert_eq!(drafts[s], whole[s][..take], "{wanted:?}, {what}: sequence {s} drafts");
                // The layers run whole blocks in every pass: their rows are those of a pass of
                // whole blocks to the bit while its products run on the decode kernels, as in
                // `several_sequences_in_one_pass_draft_what_each_drafts_alone`.
                let have = &hidden[s];
                let want = &whole_h[s][..take * c.n_embd];
                if what == "alone" || n * c.block <= ares_gpu::MAX_BATCH as usize {
                    assert!(have == want, "{wanted:?}, {what}: sequence {s}'s hidden rows differ");
                } else {
                    let err: f32 = have.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
                    let norm: f32 = want.iter().map(|a| a * a).sum();
                    assert!((err / norm).sqrt() < 0.01, "{wanted:?}, {what}: sequence {s}'s rows");
                }
                assert_eq!(
                    tree[s],
                    whole_trees[s][..take],
                    "{wanted:?}, {what}: sequence {s}'s tree is not the prefix of the whole one's"
                );
            }
        }
    }
}

/// The output of one drafter pass on a device: the drafts of the walk and the lattice the
/// selector kept, in the layout of `DflashKernels::select` (each position `k + k * k` floats).
struct DeviceOutcome {
    drafts: Vec<u32>,
    lattice: Vec<f32>,
    stride: usize,
    k: usize,
}

/// One window of a drafter file on a backend, all taps and the accepted rows in the ring.
fn drafter_run<B: Gpu>(path: &std::path::Path, device: &B::Device) -> DeviceOutcome {
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let (d, taps) = (c.n_embd, c.target_layers.len());
    let mut rng = Normal(0x0c0d_ed1f);
    const PROMPT: usize = 40;
    const KEPT: usize = 3;
    let window = c.block;
    let tap_rows: Vec<Vec<f32>> = (0..PROMPT + window).map(|_| rng.vec(taps * d, 1.0)).collect();
    let anchor = rng.vec(d, 0.02);
    let mask = rng.vec(d, 0.02);
    const HEAD: usize = 4096;
    let head = rng.vec(HEAD * d, 4.0 / (d as f32).sqrt());
    let head_of = |h: &[f32]| -> Vec<f32> {
        h.chunks_exact(d)
            .flat_map(|row| {
                head.chunks_exact(d)
                    .map(move |w| w.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect()
    };
    let newest = 1234u32;
    let position = (PROMPT + KEPT) as u32;
    let kernels = B::Kernels::load(device).unwrap();
    let stream = B::Stream::new(device).unwrap();
    let mut ledger = Ledger::new("test", device.mem_info().unwrap().0);
    let setup = DrafterSetup {
        max_slots: 1,
        max_rows: 64,
        window_rows: window as u32,
        head_rows: HEAD as u32,
        trees: true,
    };
    let mut drafter: Drafter<B> =
        Drafter::open(&c, &w, device, &kernels, &mut ledger, setup, mask).unwrap();
    for (from, rows) in [(0, PROMPT), (PROMPT, window)] {
        let step: Vec<(u32, u32)> = (from..from + rows).map(|p| (0, p as u32)).collect();
        drafter.begin_step(&stream, &step).unwrap();
        let mut held = Vec::new();
        for t in 0..taps {
            let values: Vec<f32> = (from..from + rows)
                .flat_map(|p| tap_rows[p][t * d..(t + 1) * d].to_vec())
                .collect();
            let buf = upload::<B>(device, &values);
            drafter.tap(&kernels, &stream, t, buf.ptr(), 1, 0, d as u32, 0, rows as u32).unwrap();
            held.push(buf);
        }
        drafter.inject(&kernels, &stream).unwrap();
        stream.synchronize().unwrap();
        drop(held);
    }
    drafter.run_layers(c.n_layer);
    let drafted = c.drafts() as u32;
    let seqs =
        [PassSeq { slot: 0, position, newest, record_row: u32::MAX, wanted: drafted, place: 0 }];
    let embed = |token: u32| {
        assert_eq!(token, newest);
        anchor.clone()
    };
    let (h_at, rows) = drafter.pass_layers(&kernels, &stream, &seqs, &embed).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(rows as usize, c.drafts());
    let (scratch, _, h_off, logits_at) = drafter.lattice();
    assert_eq!(scratch.ptr().offset(h_off), h_at);
    let h = read_f32::<B>(scratch, h_off, rows as usize * d);
    let logits = head_of(&h);
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    scratch.write(logits_at, &bytes).unwrap();
    let drafts = B::DeviceBuffer::new(device, 64).unwrap();
    drafter.pass_select(&kernels, &stream, DevicePtr::NULL, DevicePtr::NULL, drafts.ptr()).unwrap();
    stream.synchronize().unwrap();
    let k = c.top_k;
    let stride = k + k * k;
    let (scratch, lattice_at, ..) = drafter.lattice();
    let lattice = read_f32::<B>(scratch, lattice_at, c.drafts() * stride);
    let mut raw = vec![0u8; c.drafts() * 4];
    drafts.read(0, &mut raw).unwrap();
    let drafts = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    DeviceOutcome { drafts, lattice, stride, k }
}

/// The walk of a device's lattice: at each position the token it picks and the row it picks
/// from, as (candidate, score).
fn walk_of(out: &DeviceOutcome) -> Vec<(u32, Vec<(u32, f32)>)> {
    let (k, stride) = (out.k, out.stride);
    let mut picked = 0usize;
    let mut walk = Vec::new();
    for j in 0..out.lattice.len() / stride {
        let tokens = &out.lattice[j * stride..j * stride + k];
        let row = &out.lattice[j * stride + k + picked * k..j * stride + k + (picked + 1) * k];
        // The first of equal scores, as the device's walk takes it.
        let best = (1..k).fold(0, |best, c| if row[c] > row[best] { c } else { best });
        let candidates = tokens.iter().zip(row).map(|(t, s)| (*t as u32, *s)).collect();
        walk.push((tokens[best] as u32, candidates));
        picked = best;
    }
    walk
}

/// In the row `walk` picks from at position `j`, the chance of `other` against that of `own`
/// (0 where either is no candidate there).
fn share_at(walk: &[(u32, Vec<(u32, f32)>)], j: usize, own: u32, other: u32) -> f32 {
    let score = |token: u32| walk[j].1.iter().find(|(t, _)| *t == token).map(|(_, s)| *s);
    match (score(own), score(other)) {
        (Some(own), Some(other)) => (other - own).exp(),
        _ => 0.0,
    }
}

/// One window of the 27B's drafter (`ARES_TEST_DFLASH_27B`) and of Muse Glimmer's
/// (`ARES_TEST_DFLASH_GLIMMER`) on CUDA and on Vulkan, with the same taps, head and rows: each
/// device's drafts are the walk of its lattice, and the two draft the same up to a near tie.
#[test]
fn the_drafter_drafts_the_same_on_cuda_and_vulkan() {
    if !common::gpu::enabled() || !common::gpu::vulkan_enabled() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 and ARES_TEST_VULKAN=1");
        return;
    }
    let cuda = common::gpu::gpu().unwrap();
    let Some(vulkan) = common::gpu::vulkan() else { return };
    for name in ["ARES_TEST_DFLASH_27B", "ARES_TEST_DFLASH_GLIMMER"] {
        let Some(path) = file(name) else { continue };
        let cuda_out = drafter_run::<Cuda>(&path, cuda);
        let vulkan_out = drafter_run::<Vulkan>(&path, vulkan);
        let cuda_walk = walk_of(&cuda_out);
        let vulkan_walk = walk_of(&vulkan_out);
        for (label, out, walk) in
            [("CUDA", &cuda_out, &cuda_walk), ("Vulkan", &vulkan_out, &vulkan_walk)]
        {
            for (j, (draft, (token, _))) in out.drafts.iter().zip(walk.iter()).enumerate() {
                assert_eq!(*draft, *token, "{name} {label}: draft {j} is not the walk's");
            }
        }
        for (j, (a, b)) in cuda_out.drafts.iter().zip(&vulkan_out.drafts).enumerate() {
            if a == b {
                continue;
            }
            // Where they part, each backend's pick and the other's are a near tie in its own
            // row: the other's has at least half the chance of its own, the measure the
            // reference test takes. The backends round the activations of more than 8 rows (the
            // prompt's inject) otherwise: Vulkan's int8 tile kernel is Q4_K's alone.
            let (cuda_share, vulkan_share) =
                (share_at(&cuda_walk, j, *a, *b), share_at(&vulkan_walk, j, *b, *a));
            eprintln!(
                "{name}: drafts part at position {j}: CUDA {a} (Vulkan's has {cuda_share:.3} of \
                 its chance), Vulkan {b} (CUDA's has {vulkan_share:.3} of its chance)"
            );
            assert!(
                cuda_share >= 0.5 && vulkan_share >= 0.5,
                "{name}: drafts part at position {j} without a near tie: {a} against {b}, \
                 shares {cuda_share} and {vulkan_share}"
            );
            break;
        }
    }
}
