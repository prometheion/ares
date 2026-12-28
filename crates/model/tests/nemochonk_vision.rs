//! Mistral 5 Nano's image projector (`pixtral`) on the host: its configuration,
//! the refusals by name, the size rule, patches, positions, row breaks and the
//! reference pass on a small made-up projector. Nothing here needs a file or a
//! device.

use ares_gguf::{Gguf, GgufBuilder};
use ares_model::nemochonk::vision::config::{ARCHITECTURE, Config, PROJECTOR_TYPE};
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
