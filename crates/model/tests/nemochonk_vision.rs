//! Mistral 5 Nano's image projector (`pixtral`) on the host: its configuration,
//! the refusals by name, the size rule, patches, positions, row breaks and the
//! reference pass on a small made-up projector. Nothing here needs a file or a
//! device.

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::nemochonk::vision::config::{ARCHITECTURE, Config, PROJECTOR_TYPE};
use ares_model::nemochonk::vision::image::{
    IMG_BREAK, IMG_END, Order, Row, normalize, patch_rows, resize, target_size,
};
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
    assert_eq!((c.pre_ln, c.post_ln, c.input_norm), (s.pre_ln, s.post_ln, s.input_norm));
    assert_eq!((c.pre_ln, c.post_ln, c.input_norm), (true, false, true));
    let w = Weights::load(&gguf, &c).unwrap();
    assert_eq!(w.blocks.len(), 2);
    assert_eq!(w.img_break.len(), 20);
    assert_eq!((w.patch.len(), w.patch_merger.cols(), w.patch_merger.rows()), (27 * 32, 128, 32));
    assert_eq!((w.mm[0].cols(), w.mm[0].rows()), (32, 26));
    assert_eq!((w.mm[1].cols(), w.mm[1].rows()), (26, 20));
    assert!(w.pre_ln.is_some() && w.post_ln.is_none() && w.input_norm.is_some());

    // The norms the file holds are the ones the description names.
    let shape = Shape { pre_ln: false, post_ln: true, input_norm: false, ..Shape::small() };
    let gguf = open(Synthetic::new(shape).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    assert_eq!((c.pre_ln, c.post_ln, c.input_norm), (false, true, false));
    let w = Weights::load(&gguf, &c).unwrap();
    assert!(w.pre_ln.is_none() && w.post_ln.is_some() && w.input_norm.is_none());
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
    let e = error(small.builder_except(&["mm.input_norm.weight"]).tensor_f32(
        "mm.input_norm.bias",
        &[32],
        &[0.0; 32],
    ));
    assert!(e.contains("mm.input_norm.bias"), "{e}");

    // A head that cannot be rotated, and preprocessing limits that overflow.
    let bad_head = Shape { n_embd: 12, n_head: 2, ..Shape::small() };
    let e = error(Synthetic::new(bad_head).builder());
    assert!(e.contains("12 / 2"), "{e}");
    let huge = Shape { longest_edge: 100_000, ..Shape::small() };
    let e = error(Synthetic::new(huge).builder());
    assert!(e.contains("preproc_image_size"), "{e}");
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
        input_norm: true,
    }
}

/// The size rule of llama.cpp's `mtmd_image_preprocessor_longest_edge::get_target_size`
/// and `calc_size_preserved_ratio` (`tools/mtmd/mtmd-image.cpp:1083-1114` and
/// `:192-233`, at 50283ac) with the pixtral keys of the real file
/// (`mtmd-model.cpp:496-529`: longest side 1540, patch 14, merge 2, align 28,
/// `image_resize_algo` `bicubic_opencv` so the pre-scale rounds half to even).
/// The values were worked out by hand from that rule (and checked against a
/// transcript of the two functions in Python).
#[test]
fn the_size_rule_gives_the_sizes_of_llama_cpp() {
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
