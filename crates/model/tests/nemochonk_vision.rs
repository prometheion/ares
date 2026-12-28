//! Mistral 5 Nano's image projector (`pixtral`) on the host: its configuration,
//! the refusals by name, the size rule, patches, positions, row breaks and the
//! reference pass on a small made-up projector. Nothing here needs a file or a
//! device.

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::nemochonk::vision::config::{ARCHITECTURE, Config, PROJECTOR_TYPE};
use ares_model::nemochonk::vision::image::{
    IMG_BREAK, IMG_END, Order, Row, normalize, patch_rows, resize, target_size,
};
use ares_model::nemochonk::vision::reference::{Arithmetic, Reference, Rows, Stage};
use ares_model::nemochonk::vision::synthetic::{Shape, Synthetic};
use ares_model::nemochonk::vision::weights::Weights;
use ares_testing::temp::TempDir;

/// A GGUF of made-up bytes, in a directory of its own that goes with it.
struct File {
    gguf: Gguf,
    _dir: TempDir,
}

impl std::ops::Deref for File {
    type Target = Gguf;

    fn deref(&self) -> &Gguf {
        &self.gguf
    }
}

fn open(bytes: Vec<u8>) -> File {
    let dir = TempDir::new("nemochonk-vision");
    let gguf = Gguf::open(dir.file("mmproj.gguf", &bytes)).expect("a GGUF");
    File { gguf, _dir: dir }
}

#[test]
fn the_configuration_is_read_from_the_metadata_and_the_tables() {
    let gguf = open(Synthetic::small(1).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let s = Shape::small();
    assert_eq!((ARCHITECTURE, PROJECTOR_TYPE), ("clip", "pixtral"));
    assert_eq!(
        (c.patch, c.merge, c.n_embd, c.n_ff, c.n_layer, c.n_head),
        (s.patch, s.merge, s.n_embd, s.n_ff, s.n_layer, s.n_head)
    );
    assert_eq!(
        (c.n_adapter, c.n_out, c.image_size, c.longest_edge),
        (s.n_adapter, s.n_out, s.image_size, s.longest_edge)
    );
    assert_eq!((c.head_dim(), c.patch_len(), c.align(), c.merged_width()), (8, 27, 6, 128));
    assert_eq!((c.mean, c.std, c.eps, c.rope_base), (s.mean, s.std, s.eps, s.rope_base));
    assert_eq!(c.rope_base, 10000.0);
    assert_eq!((c.pre_ln, c.post_ln), (s.pre_ln, s.post_ln));
    assert_eq!((c.pre_ln, c.post_ln), (true, false));
    let w = Weights::load(&gguf, &c).unwrap();
    assert_eq!(w.blocks.len(), 2);
    assert_eq!(w.img_break.len(), 20);
    assert_eq!((w.patch.len(), w.patch_merger.cols(), w.patch_merger.rows()), (27 * 32, 128, 32));
    assert_eq!((w.mm[0].cols(), w.mm[0].rows()), (32, 26));
    assert_eq!((w.mm[1].cols(), w.mm[1].rows()), (26, 20));
    assert_eq!(w.input_norm.len(), 32);
    assert!(w.pre_ln.is_some() && w.post_ln.is_none());

    // The norms the file holds are the ones the description names.
    let shape = Shape { pre_ln: false, post_ln: true, ..Shape::small() };
    let gguf = open(Synthetic::new(shape).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    assert_eq!((c.pre_ln, c.post_ln), (false, true));
    let w = Weights::load(&gguf, &c).unwrap();
    assert!(w.pre_ln.is_none() && w.post_ln.is_some());
}

/// A key the pass does not know, another projector type, a missing key, a
/// tensor too many or of another shape are refused by name.
#[test]
fn a_file_of_another_shape_is_refused_by_name() {
    let error = |b: GgufBuilder| {
        let gguf = open(b.build());
        match Config::from_gguf(&gguf) {
            Err(e) => e.to_string(),
            Ok(c) => {
                Weights::load(&gguf, &c).map(|_| String::new()).unwrap_or_else(|e| e.to_string())
            }
        }
    };
    let small = Synthetic::small(2);

    let e = error(small.builder().u32("clip.vision.window_size", 8));
    assert!(e.contains("clip.vision.window_size"), "{e}");
    let e = error(
        small.builder_except(&["general.architecture"]).str("general.architecture", "qwen35"),
    );
    assert!(e.contains("general.architecture") && e.contains("clip"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.projector_type"])
            .str("clip.projector_type", "muse-glimmer-1.5"),
    );
    assert!(e.contains("clip.projector_type") && e.contains("pixtral"), "{e}");
    for key in [
        "clip.projector_type",
        "clip.vision.patch_size",
        "clip.rope.freq_base",
        "clip.use_silu",
        "clip.vision.preproc_image_size",
        "clip.vision.spatial_merge_size",
        "clip.vision.image_resize_algo",
        "clip.vision.projection_dim",
        "clip.vision.image_mean",
    ] {
        let e = error(small.builder_except(&[key]));
        assert!(e.contains(key), "{key}: missing key gave '{e}'");
    }
    let e = error(
        small.builder_except(&["clip.has_vision_encoder"]).bool("clip.has_vision_encoder", false),
    );
    assert!(e.contains("clip.has_vision_encoder"), "{e}");
    let e = error(small.builder_except(&["clip.use_silu"]).bool("clip.use_silu", false));
    assert!(e.contains("clip.use_silu"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.spatial_merge_size"])
            .u32("clip.vision.spatial_merge_size", 3),
    );
    assert!(e.contains("spatial_merge_size") && e.contains("2 x 2"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.image_resize_algo"])
            .str("clip.vision.image_resize_algo", "bilinear"),
    );
    assert!(e.contains("clip.vision.image_resize_algo") && e.contains("bicubic_opencv"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.image_mean"])
            .f32_array("clip.vision.image_mean", &[0.5, 0.5]),
    );
    assert!(e.contains("clip.vision.image_mean"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.image_std"])
            .f32_array("clip.vision.image_std", &[0.5, 0.0, 0.5]),
    );
    assert!(e.contains("clip.vision.image_std"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.block_count"])
            .u32("clip.vision.block_count", (ares_max_blocks() + 1) as u32),
    );
    assert!(e.contains("clip.vision.block_count"), "{e}");

    // The table reads the adapter's hidden width from mm.1.weight.
    let e = error(small.builder_except(&["mm.1.weight"]));
    assert!(e.contains("mm.1.weight"), "{e}");

    // A tensor missing, of another shape, or one nobody reads.
    let e = error(small.builder_except(&["v.blk.0.attn_q.weight"]));
    assert!(e.contains("v.blk.0.attn_q.weight"), "{e}");
    let e = error(small.builder_except(&["v.blk.1.ffn_down.weight"]).tensor_f32(
        "v.blk.1.ffn_down.weight",
        &[44, 31],
        &[0.0; 44 * 31],
    ));
    assert!(e.contains("v.blk.1.ffn_down.weight"), "{e}");
    let e = error(small.builder_except(&["v.patch_embd.weight"]).tensor_f32(
        "v.patch_embd.weight",
        &[3, 3, 3, 31],
        &[0.0; 3 * 3 * 3 * 31],
    ));
    assert!(e.contains("v.patch_embd.weight"), "{e}");
    let e = error(small.builder().tensor_f32("v.patch_embd.weight.1", &[3, 3, 3, 32], &[0.0; 864]));
    assert!(e.contains("v.patch_embd.weight.1") && e.contains("the projector"), "{e}");
    let e = error(small.builder().tensor_f32("mm.input_norm.bias", &[32], &[0.0; 32]));
    assert!(e.contains("mm.input_norm.bias"), "{e}");

    // mm.input_norm is required.
    let e = error(small.builder_except(&["mm.input_norm.weight"]));
    assert!(e.contains("mm.input_norm.weight"), "{e}");

    // A head that cannot be rotated, and preprocessing limits that overflow.
    let bad_head = Shape { n_embd: 12, n_head: 2, ..Shape::small() };
    let e = error(Synthetic::new(bad_head).builder());
    assert!(e.contains("12 / 2"), "{e}");
    let huge = Shape { longest_edge: 100_000, ..Shape::small() };
    let e = error(Synthetic::new(huge).builder());
    assert!(e.contains("preproc_image_size"), "{e}");

    // Sizes whose arithmetic would overflow the host are refused by name.
    let e = error(
        small
            .builder_except(&["clip.vision.preproc_image_size"])
            .u64("clip.vision.preproc_image_size", u64::MAX),
    );
    assert!(e.contains("clip.vision.preproc_image_size"), "{e}");
    let e = error(
        small.builder_except(&["clip.vision.patch_size"]).u64("clip.vision.patch_size", u64::MAX),
    );
    assert!(e.contains("clip.vision.patch_size"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.embedding_length", "clip.vision.attention.head_count"])
            .u64("clip.vision.embedding_length", 1 << 62)
            .u32("clip.vision.attention.head_count", 1),
    );
    assert!(e.contains("embedding_length"), "{e}");
    // A float that is not finite after the cast to f32 is refused by name.
    let e = error(small.builder_except(&["clip.rope.freq_base"]).raw(
        "clip.rope.freq_base",
        ares_gguf::ValueType::F64,
        &1e39f64.to_le_bytes(),
    ));
    assert!(e.contains("clip.rope.freq_base") && e.contains("finite"), "{e}");
    let e = error(small.builder_except(&["clip.vision.attention.layer_norm_epsilon"]).raw(
        "clip.vision.attention.layer_norm_epsilon",
        ares_gguf::ValueType::F64,
        &1e39f64.to_le_bytes(),
    ));
    assert!(e.contains("clip.vision.attention.layer_norm_epsilon") && e.contains("finite"), "{e}");
}

fn ares_max_blocks() -> usize {
    // The bound the configuration uses for block_count (crate::files::MAX_BLOCKS).
    4096
}

/// The real projector's shape (`mmproj-BF16.gguf`), as far as the size rule
/// and the tests that need its sizes are concerned.
fn real() -> Config {
    Config {
        patch: 14,
        merge: 2,
        n_embd: 2048,
        n_ff: 6144,
        n_layer: 30,
        n_head: 16,
        eps: 1e-5,
        rope_base: 10000.0,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_out: 3072,
        n_adapter: 3072,
        image_size: 1540,
        longest_edge: 1540,
        pre_ln: true,
        post_ln: false,
    }
}

/// The size rule of llama.cpp's `mtmd_image_preprocessor_longest_edge::get_target_size`
/// and `calc_size_preserved_ratio` (`tools/mtmd/mtmd-image.cpp:1083-1114` and
/// `:192-233`, at 50283ac) with the pixtral keys of the real file
/// (`mtmd-model.cpp:496-529`: longest side 1540, patch 14, merge 2, align 28,
/// `image_resize_algo` `bicubic_opencv` so the pre-scale rounds half to even).
/// This is llama.cpp's rule at `--image-max-tokens 3025` (55 x 55 merged cells).
/// By itself llama.cpp caps images at 2116 tokens (`mtmd-model.h:297-300`), where
/// 1540 x 1540 becomes 1288 x 1288; Ares keeps the maker's 3025.
/// The values were worked out by hand from that rule (and checked against a
/// transcript of the two functions in Python).
#[test]
fn the_size_rule_is_llama_cpp_s_at_3025_tokens() {
    let c = real();
    let size = |w, h| target_size(&c, w, h).unwrap();
    // (width, height, target width, target height)
    let cases = [
        // Tiny: both sides go up to one cell of 28 pixels.
        (1, 1, 28, 28),
        // One patch (14 px) and one cell (28 px).
        (14, 14, 28, 28),
        (28, 28, 28, 28),
        // Not divisible by 28: both sides round up to the next cell.
        (640, 480, 644, 504),
        (641, 481, 644, 504),
        // Very wide and very high: the long side becomes 1540 (55 cells), the
        // short side is the rounded-down short edge raised to one cell.
        (4000, 10, 1540, 28),
        (10, 4000, 28, 1540),
        (10000, 1, 1540, 28),
        (1, 10000, 28, 1540),
        (5000, 20, 1540, 28),
        // Larger than the largest side: ratio 3000 / 1540, 2000 / ratio = 1026.67
        // -> nearbyint 1027 -> ceil(1027 / 28) = 37 cells -> 1036.
        (3000, 2000, 1540, 1036),
        // 1920 x 1080: 1080 * 1540 / 1920 = 866.25 -> 866 -> ceil(866/28)=31 -> 868.
        (1920, 1080, 1540, 868),
        // A tie in the pre-scale goes to even: 57 * 1540 / 3080 = 28.5 -> 28,
        // which is one cell; 58 / 2 = 29 -> ceil to 56.
        (3080, 57, 1540, 28),
        (57, 3080, 28, 1540),
        (3080, 58, 1540, 56),
        // The largest side itself, and just above it.
        (1540, 1540, 1540, 1540),
        (1541, 1541, 1540, 1540),
        (1540, 100, 1540, 112),
    ];
    for (w, h, tw, th) in cases {
        assert_eq!(size(w, h), (tw, th), "{w} x {h}");
    }
    for (w, h, _, _) in cases {
        let (tw, th) = size(w, h);
        let (nx, ny) = (tw / 28, th / 28);
        assert!(tw % 28 == 0 && th % 28 == 0 && tw <= 1540 && th <= 1540);
        assert!(nx * ny <= 55 * 55, "{w} x {h}: {nx} x {ny} cells");
    }
    // The synthetic projector's longest edge is 36, not its `vision.image_size` of 48:
    // 40 x 40 scales to 36 x 36 with the former and would be 42 x 42 with the latter.
    let s = Config::from_gguf(&open(Synthetic::small(1).bytes())).unwrap();
    assert_eq!(target_size(&s, 40, 40).unwrap(), (36, 36));
    assert_eq!(target_size(&s, 3, 3).unwrap(), (6, 6));
    assert!(target_size(&c, 0, 10).is_err());
    let e = target_size(&c, usize::MAX, 10).unwrap_err().to_string();
    assert!(e.contains("size rule"), "{e}");
}

/// The resize is llama.cpp's OpenCV bicubic (`mtmd_image_f32::resize_bicubic_opencv`,
/// `tools/mtmd/mtmd-image.cpp:37-93`): a = -0.75, four taps clamped at the edges, f32
/// arithmetic without clipping, then divided by 255. The expected values are worked out by
/// the filter's weights: 4 -> 2 has x = y = 0.5 and weights
/// [a x y^2, ((a+2)x-(a+3))x^2+1, ...] = [-0.09375, 0.59375, 0.59375, -0.09375], so the
/// first output of [0, 0, 255, 255] is -0.09375 and the second 1.09375 (overshoot is kept).
#[test]
fn pixels_are_resized_and_normalised_as_llama_cpp_does() {
    let gray = |values: &[u8]| -> Vec<u8> { values.iter().flat_map(|v| [*v; 3]).collect() };
    let at =
        |pixels: &[f32]| -> Vec<f32> { pixels.as_chunks::<3>().0.iter().map(|p| p[0]).collect() };
    assert_eq!(at(&resize(&gray(&[0, 0, 255, 255]), 4, 1, 2, 1)), [-0.09375, 1.09375]);
    assert_eq!(at(&resize(&gray(&[0, 0, 255, 255]), 1, 4, 1, 2)), [-0.09375, 1.09375]);
    let up = resize(&gray(&[100, 200]), 2, 1, 4, 1);
    assert_eq!(at(&up), [0.350_796_58, 0.481_004_9, 0.695_465_7, 0.825_674]);
    assert!(up.as_chunks::<3>().0.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    // The same size is the bytes divided by 255, and the channels stay apart.
    assert_eq!(resize(&[0, 128, 255], 1, 1, 1, 1), [0.0, 128.0 / 255.0, 1.0]);
    let flat: Vec<u8> = [9u8, 130, 250].repeat(7 * 5);
    let resized = resize(&flat, 7, 5, 9, 13);
    for pixel in resized.as_chunks::<3>().0 {
        for (got, want) in pixel.iter().zip([9.0f32 / 255.0, 130.0 / 255.0, 250.0 / 255.0]) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    // `(value - mean) / std` per channel, in f32 (`mtmd-impl.h:966-975`).
    let c = Config::from_gguf(&open(Synthetic::small(1).bytes())).unwrap();
    let pixels = [0.0f32, 0.5, 1.0];
    let got = normalize(&c, &pixels);
    let want = [(0.0f32 - 0.5) / 0.5, (0.5f32 - 0.4) / 0.25, (1.0f32 - 0.3) / 0.2];
    assert_eq!(got, want);
}

/// The patches are cut in raster order (row by row, left to right), each row channel,
/// patch row, column (llama.cpp's conv2d with the patch kernel's layout, mtmd-graph.cpp:342-352);
/// their 2D rotary positions are (column, row) with no offset
/// (mtmd-subcontext.cpp:2067-2079). A 2 x 2 cell of patches is gathered row by row into its
/// merged row in the output's order (pixtral.cpp:35-53, im2col in ops.cpp:6923-6956).
#[test]
fn patches_keep_the_order_positions_and_merge_of_llama_cpp() {
    let c = Config::from_gguf(&open(Synthetic::small(1).bytes())).unwrap();
    let (width, height) = (12, 12); // 4 x 4 patches of 3 x 3 pixels: 2 x 2 cells
    let pixels: Vec<f32> = (0..width * height * 3).map(|i| i as f32).collect();
    let (rows, order) = patch_rows(&c, &pixels, width, height).unwrap();
    assert_eq!((order.pw, order.ph, order.n_patches()), (4, 4, 16));
    assert_eq!(
        order.places,
        [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
        ]
    );
    // The position of each patch is (pos_w, pos_h) = (column, row).
    for (i, &(x, y)) in order.places.iter().enumerate() {
        assert_eq!((x as usize, y as usize), (i % 4, i / 4));
    }
    // Row i of the patches: channel, then the patch's pixel rows, then its columns.
    assert_eq!(rows.len(), 16 * 27);
    for (i, &(px, py)) in order.places.iter().enumerate() {
        let (px, py) = (px as usize, py as usize);
        let mut want = Vec::with_capacity(27);
        for channel in 0..3 {
            for ky in 0..3 {
                for kx in 0..3 {
                    let x = px * 3 + kx;
                    let y = py * 3 + ky;
                    want.push(pixels[(y * width + x) * 3 + channel]);
                }
            }
        }
        assert_eq!(&rows[i * 27..(i + 1) * 27], want.as_slice(), "patch {i}");
    }
    // Cells in row-major order; inside a cell the patches are (0,0), (0,1), (1,0), (1,1)
    // of its 2 x 2 block (s = dy * 2 + dx), which the file stores as c * 4 + s.
    assert_eq!(order.gather, [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
    assert_eq!((order.cells(), order.lines()), (4, 2));

    // Breaks: one [IMG_BREAK] row after every output line but the last, and no row after
    // the last; [IMG_END] is the text marker after the image.
    assert_eq!(order.rows(), [Row::Cell(0), Row::Cell(1), Row::Break, Row::Cell(2), Row::Cell(3),]);
    assert_eq!(order.n_tokens(), 5);
    let wide = Order::new(6, 6); // 3 x 3 cells: 9 cells and 2 breaks
    assert_eq!(wide.n_tokens(), 11);
    assert_eq!(wide.rows().iter().filter(|r| **r == Row::Break).count(), 2);
    assert_eq!(wide.rows()[3], Row::Break);
    assert_eq!(wide.rows()[7], Row::Break);
    assert_eq!((IMG_BREAK, IMG_END), ("[IMG_BREAK]", "[IMG_END]"));

    // An image not made of merged patches, or with the wrong number of values, is refused.
    let e = patch_rows(&c, &pixels, 7, 6).unwrap_err().to_string();
    assert!(e.contains("squares of 6 pixels"), "{e}");
    let e = patch_rows(&c, &pixels[1..], width, height).unwrap_err().to_string();
    assert!(e.contains("three values for every pixel"), "{e}");
}

/// Normalised pixels from a seed.
fn pixels(width: usize, height: usize, seed: u64) -> Vec<f32> {
    let mut rng = ares_testing::Rng(seed);
    (0..width * height * 3).map(|_| rng.unit()).collect()
}

fn trace(
    r: &Reference<'_>,
    pixels: &[f32],
    width: usize,
    height: usize,
) -> (Vec<(Stage, Vec<f32>)>, Rows) {
    let mut stages = Vec::new();
    let rows = r
        .encode_traced(pixels, width, height, &mut |stage, values| {
            stages.push((stage, values.to_vec()));
        })
        .unwrap();
    (stages, rows)
}

fn stage(stages: &[(Stage, Vec<f32>)], which: Stage) -> &[f32] {
    stages.iter().find(|(s, _)| *s == which).map(|(_, v)| v.as_slice()).unwrap()
}

/// The reference computes every stage of the pass and the image's rows, with the
/// `[IMG_BREAK]` rows after each line but the last, and the same bits on one thread.
#[test]
fn the_reference_stages_and_rows_of_the_made_up_projector() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    let p = pixels(12, 12, 5); // 4 x 4 patches of 3 x 3: 2 x 2 merged cells
    let (stages, rows) = trace(&r, &p, 12, 12);
    let mut expected = vec![Stage::Patches, Stage::PreNorm];
    for l in 0..2 {
        expected.extend([
            Stage::Ln1(l),
            Stage::QueryRotated(l),
            Stage::KeyRotated(l),
            Stage::Value(l),
            Stage::Attention(l),
            Stage::AttentionOut(l),
            Stage::Residual(l),
            Stage::Ln2(l),
            Stage::Hidden(l),
            Stage::Mlp(l),
            Stage::Block(l),
        ]);
    }
    expected.extend([
        Stage::PostNorm,
        Stage::InputNorm,
        Stage::Merged,
        Stage::Merger,
        Stage::AdapterHidden,
        Stage::AdapterOut,
        Stage::Output,
    ]);
    assert_eq!(stages.iter().map(|(s, _)| *s).collect::<Vec<_>>(), expected);
    let e = c.n_embd;
    let n = 16;
    for s in [Stage::Patches, Stage::PreNorm, Stage::PostNorm, Stage::InputNorm] {
        assert_eq!(stage(&stages, s).len(), n * e, "{s:?}");
    }
    for l in 0..2 {
        assert_eq!(stage(&stages, Stage::Ln1(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::QueryRotated(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::KeyRotated(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Value(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Attention(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::AttentionOut(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Residual(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Ln2(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Hidden(l)).len(), n * c.n_ff);
        assert_eq!(stage(&stages, Stage::Mlp(l)).len(), n * e);
        assert_eq!(stage(&stages, Stage::Block(l)).len(), n * e);
    }
    assert_eq!(stage(&stages, Stage::Merged).len(), 4 * c.merged_width());
    assert_eq!(stage(&stages, Stage::Merger).len(), 4 * e);
    assert_eq!(stage(&stages, Stage::AdapterHidden).len(), 4 * c.n_adapter);
    assert_eq!(stage(&stages, Stage::AdapterOut).len(), 4 * c.n_out);
    for (s, values) in &stages {
        assert!(values.iter().all(|v| v.is_finite()), "{s:?}");
    }

    // The output rows: 2 x 2 cells, then one [IMG_BREAK] row between the two lines.
    assert_eq!((rows.nx, rows.ny, rows.width), (2, 2, 20));
    assert_eq!(rows.n_rows(), 5);
    assert_eq!(rows.data.len(), 5 * 20);
    assert_eq!(rows.data, stage(&stages, Stage::Output));
    let out = stage(&stages, Stage::AdapterOut);
    for (cell, from) in [(0, 0), (1, 20), (3, 40), (4, 60)] {
        let row = &rows.data[cell * 20..(cell + 1) * 20];
        assert_eq!(row, &out[from..from + 20], "row {cell}");
    }
    assert_eq!(&rows.data[2 * 20..3 * 20], w.img_break.as_slice());
    assert_eq!(IMG_END, "[IMG_END]");
    assert!(rows.data.iter().all(|v| v.is_finite()));

    let one = r.with_threads(1).encode(&p, 12, 12).unwrap();
    assert_eq!(one, rows, "the rows do not depend on the threads");
}

/// One line alone against the same line in a larger image where the positions
/// allow it: the top line of a 2 x 1-cell image and of a 2 x 2-cell image has
/// the same patches at the same 2D positions (columns 0..4, rows 0 and 1), so
/// every stage before attention is identical; attention itself reads the whole
/// image and differs. The outputs of the one-line image have no break row.
#[test]
fn a_line_alone_matches_the_same_line_of_a_larger_image_before_attention() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    let a = pixels(12, 6, 11); // 4 x 2 patches: 2 x 1 cells, one line
    let mut b = pixels(12, 12, 12);
    b[..12 * 6 * 3].copy_from_slice(&a);
    let (_, order_a) = patch_rows(&c, &a, 12, 6).unwrap();
    let (_, order_b) = patch_rows(&c, &b, 12, 12).unwrap();
    assert_eq!(order_a.places, order_b.places[..8]);
    let (stages_a, rows_a) = trace(&r, &a, 12, 6);
    let (stages_b, rows_b) = trace(&r, &b, 12, 12);
    let e = c.n_embd;
    for s in [
        Stage::Patches,
        Stage::PreNorm,
        Stage::Ln1(0),
        Stage::QueryRotated(0),
        Stage::KeyRotated(0),
        Stage::Value(0),
    ] {
        assert_eq!(stage(&stages_a, s), &stage(&stages_b, s)[..8 * e], "{s:?}");
    }
    assert_ne!(
        stage(&stages_a, Stage::Attention(0)),
        &stage(&stages_b, Stage::Attention(0))[..8 * e]
    );
    assert_ne!(stage(&stages_a, Stage::Output), &stage(&stages_b, Stage::Output)[..2 * 20]);
    assert_eq!(rows_a.n_rows(), 2, "one line has no [IMG_BREAK] row");
    assert_eq!(rows_b.n_rows(), 5, "two lines have one [IMG_BREAK] row");
    assert_eq!((rows_a.nx, rows_a.ny), (2, 1));
    assert_eq!((rows_b.nx, rows_b.ny), (2, 2));
}

fn slow_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_embd: usize,
    head_dim: usize,
    n_head: usize,
    n: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f32; n * n_embd];
    for i in 0..n {
        for head in 0..n_head {
            let at = |row: &[f32], d: usize| row[i * n_embd + head * head_dim + d];
            let key_at = |row: &[f32], j: usize, d: usize| row[j * n_embd + head * head_dim + d];
            let mut scores = vec![0.0f64; n];
            for (j, score) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(at(q, d)) * f64::from(key_at(k, j, d));
                }
                *score = dot * scale;
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head_dim {
                let mut sum = 0.0f64;
                for (j, weight) in weights.iter().enumerate() {
                    sum += weight * f64::from(key_at(v, j, d));
                }
                out[i * n_embd + head * head_dim + d] = (sum / total) as f32;
            }
        }
    }
    out
}

/// The attention of block 0, computed plainly in loops, agrees with the reference's stage.
#[test]
fn a_plain_slow_attention_agrees_with_the_reference() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    let p = pixels(12, 12, 5);
    let (stages, _) = trace(&r, &p, 12, 12);
    let (q, k, v) = (
        stage(&stages, Stage::QueryRotated(0)),
        stage(&stages, Stage::KeyRotated(0)),
        stage(&stages, Stage::Value(0)),
    );
    let slow = slow_attention(q, k, v, c.n_embd, c.head_dim(), c.n_head, 16);
    let fast = stage(&stages, Stage::Attention(0));
    let (mut worst, mut largest) = (0.0f64, 0.0f64);
    for (a, b) in fast.iter().zip(&slow) {
        worst = worst.max((f64::from(*a) - f64::from(*b)).abs());
        largest = largest.max(f64::from(*b).abs());
    }
    assert!(worst <= 1e-5 * largest.max(1.0), "largest diff {worst} against {largest}");
}

/// An image given as 8-bit RGB takes the size rule, the OpenCV bicubic resize and
/// the normalisation before the pass.
#[test]
fn encode_rgb_resizes_normalises_and_encodes() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    let rgb: Vec<u8> = (0..40 * 20 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let got = r.encode_rgb(&rgb, 40, 20).unwrap();
    let (tw, th) = target_size(&c, 40, 20).unwrap();
    assert_eq!((tw, th), (36, 18));
    let manual = r.encode(&normalize(&c, &resize(&rgb, 40, 20, tw, th)), tw, th).unwrap();
    assert_eq!(got, manual);
    assert_eq!((got.nx, got.ny, got.width), (6, 3, 20));
    assert_eq!(got.n_rows(), 6 * 3 + 3 - 1);
    let e = r.encode_rgb(&rgb[1..], 40, 20).unwrap_err().to_string();
    assert!(e.contains("three bytes for every pixel"), "{e}");
}

/// Golden values of the made-up projector `Synthetic::small(7)` on the 12 x 12
/// normalised pixels of `pixels(12, 12, 5)`: the five output rows (two cells on
/// each line and one `[IMG_BREAK]` row between the lines). They were taken from
/// the reference after its attention stage was checked against the plain loop
/// computation above, and pin its arithmetic bits; llama.cpp's own rows for
/// this made-up projector are owed (llama.cpp was not built).
#[test]
fn golden_values_of_the_made_up_projector() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    let rows = r.encode(&pixels(12, 12, 5), 12, 12).unwrap();
    let golden: [f32; 100] = [
        0.081309065,
        0.0026834905,
        -0.10653812,
        -0.22775516,
        0.26297504,
        -0.002540666,
        0.27684608,
        0.24213468,
        -0.05991048,
        -0.037011065,
        -0.26962233,
        0.21127568,
        0.31876448,
        -0.03282757,
        -0.093405776,
        -0.32791597,
        0.45170408,
        -0.32081378,
        0.10769138,
        0.21121313,
        -0.54635817,
        -0.062963404,
        -0.45295832,
        -0.014078994,
        -0.27566668,
        0.23060241,
        -0.4496435,
        0.10803914,
        -0.4550752,
        0.071480766,
        0.12929383,
        -0.023003979,
        0.7965984,
        -0.1388407,
        0.023693154,
        0.0686958,
        0.086816974,
        0.20012343,
        0.116164945,
        0.15629558,
        -0.89143634,
        0.4551059,
        -0.9210795,
        0.76731753,
        -0.6665921,
        -0.84103847,
        -0.1966523,
        -0.5253444,
        0.4163996,
        -0.58721817,
        0.47704673,
        -0.93829143,
        0.4172566,
        -0.42846394,
        0.4790491,
        -0.30744565,
        -0.99531806,
        -0.16387892,
        0.57282555,
        0.17834175,
        -0.32791916,
        -0.20344733,
        -0.49774823,
        0.21553817,
        -0.41012967,
        -0.28698552,
        -0.12844227,
        0.38342106,
        -0.6257886,
        -0.022614108,
        0.095771186,
        0.20717224,
        0.32972288,
        -0.114790216,
        0.03308392,
        0.16733976,
        -0.014615046,
        0.10565538,
        0.17215782,
        0.031637564,
        -0.51903003,
        -0.15835105,
        -0.48940215,
        0.019447163,
        -0.46356732,
        -0.44483894,
        -0.30058247,
        0.28236327,
        -0.007644856,
        0.19308102,
        0.13828121,
        0.5585478,
        0.47750735,
        -0.20469835,
        0.81215364,
        0.4637125,
        0.22597706,
        -0.15600577,
        -0.2029973,
        -0.03886072,
    ];
    assert_eq!(rows.data, golden);
}

/// One picture of `tests/golden/nemochonk-vision-llama.txt`: its RGB bytes and
/// the rows llama.cpp computed for `Synthetic::small(7)`.
struct LlamaPicture {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    rows: usize,
    row_width: usize,
    data: Vec<f32>,
}

fn llama_pictures() -> Vec<LlamaPicture> {
    let mut pictures: Vec<LlamaPicture> = Vec::new();
    for (line_no, raw) in include_str!("golden/nemochonk-vision-llama.txt").lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut words = line.split_whitespace();
        let field = words.next().unwrap();
        match field {
            "picture" => {
                let mut number = || words.next().unwrap().parse::<usize>().unwrap();
                let picture = LlamaPicture {
                    width: number(),
                    height: number(),
                    rgb: Vec::new(),
                    rows: number(),
                    row_width: number(),
                    data: Vec::new(),
                };
                assert!(words.next().is_none(), "line {}", line_no + 1);
                pictures.push(picture);
            }
            "rgb" => {
                let hex = words.next().unwrap();
                assert!(words.next().is_none(), "line {}", line_no + 1);
                let picture = pictures.last_mut().expect("a picture before its rgb");
                let nibble = |c: u8| match c {
                    b'0'..=b'9' => c - b'0',
                    b'a'..=b'f' => c - b'a' + 10,
                    other => panic!("line {}: not hex: {}", line_no + 1, other as char),
                };
                picture.rgb = hex
                    .as_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| nibble(p[0]) * 16 + nibble(p[1]))
                    .collect();
                assert_eq!(
                    picture.rgb.len(),
                    picture.width * picture.height * 3,
                    "line {}",
                    line_no + 1
                );
            }
            "row" => {
                let index: usize = words.next().unwrap().parse().unwrap();
                let picture = pictures.last_mut().expect("a picture before its rows");
                assert_eq!(index, picture.data.len() / picture.row_width, "line {}", line_no + 1);
                let row: Vec<f32> = words.map(|word| word.parse::<f32>().unwrap()).collect();
                assert_eq!(row.len(), picture.row_width, "line {}", line_no + 1);
                picture.data.extend(row);
            }
            other => panic!("line {}: unknown '{other}'", line_no + 1),
        }
    }
    for picture in &pictures {
        assert_eq!(picture.data.len(), picture.rows * picture.row_width);
    }
    assert_eq!(pictures.len(), 3);
    pictures
}

/// The bound on the picture's mean row relative RMS against llama.cpp's rows
/// for the made-up projector in `Arithmetic::ForkCpu` mode: measured 4.0e-4,
/// 7.5e-4 and 6.9e-4 on the three pictures; Exact is 1.6e-3 to 2e-3, per the
/// review's table.
const LLAMA_BOUND: f64 = 1e-3;

/// The made-up projector, in the mode that rounds as llama.cpp's CPU path
/// does, agrees with the rows llama.cpp wrote for three small pictures.
#[test]
fn the_made_up_projector_matches_llama_cpp_in_fork_cpu_mode() {
    let gguf = open(Synthetic::small(7).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w).with_arithmetic(Arithmetic::ForkCpu);
    for picture in llama_pictures() {
        let rows = r.encode_rgb(&picture.rgb, picture.width, picture.height).unwrap();
        assert_eq!(
            (rows.n_rows(), rows.width),
            (picture.rows, picture.row_width),
            "{} x {}",
            picture.width,
            picture.height
        );
        assert_eq!(rows.data.len(), picture.data.len());
        let n = picture.row_width;
        let (mut sum, mut worst) = (0.0f64, (0usize, 0.0f64));
        for i in 0..picture.rows {
            let a = &rows.data[i * n..(i + 1) * n];
            let b = &picture.data[i * n..(i + 1) * n];
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(b) {
                let d = f64::from(*x) - f64::from(*y);
                num += d * d;
                den += f64::from(*y) * f64::from(*y);
            }
            let rel = (num / den).sqrt();
            assert!(rel.is_finite(), "{} x {} row {i}: {rel}", picture.width, picture.height);
            sum += rel;
            if rel > worst.1 {
                worst = (i, rel);
            }
        }
        let mean = sum / picture.rows as f64;
        assert!(
            mean <= LLAMA_BOUND,
            "{} x {}: mean row rel RMS {mean:.3e} > {LLAMA_BOUND:.1e} (worst row {} {:.3e})",
            picture.width,
            picture.height,
            worst.0,
            worst.1
        );
    }
}
