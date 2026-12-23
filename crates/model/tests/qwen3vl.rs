//! The projector's pixel work and its reference pass on a small made-up
//! projector. Nothing here needs a file.

mod common;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_model::files::FileError;
use ares_model::qwen3vl::{
    Arithmetic, Config, Error, Limits, Reference, Resample, Stage, Weights, normalize,
    patch_position, patch_rows, resize, resize_bicubic, target_size,
};
use ares_model::synthetic::qwen3vl::{Shape as ProjectorShape, Synthetic as Projector};
use common::TempDir;

/// The real projectors' shape as far as the size rule needs it.
fn real_shape() -> Config {
    Config {
        patch: 16,
        merge: 2,
        n_embd: 1152,
        n_ff: 4304,
        n_layer: 27,
        n_head: 16,
        eps: 1e-6,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_out: 5120,
        table_side: 48,
    }
}

// --- pixels ----------------------------------------------------------------

#[test]
fn the_size_rule_gives_the_sizes_of_llama_cpp() {
    let c = real_shape();
    let size = |w, h, max_rows| target_size(&c, Limits { min_rows: 8, max_rows }, w, h).unwrap();
    // Rounded to the nearest multiple of 32, a tie to the even multiple.
    assert_eq!(size(512, 512, 4096), (512, 512));
    assert_eq!(size(640, 480, 4096), (640, 480));
    assert_eq!(size(800, 600, 4096), (800, 608));
    assert_eq!(size(1280, 720, 4096), (1280, 704));
    assert_eq!(size(1920, 1080, 4096), (1920, 1088));
    assert_eq!(size(3000, 200, 4096), (3008, 192));
    assert_eq!(size(1170, 2532, 4096), (1184, 2528));
    // 1.5 and 2.5 units both go to 2.
    assert_eq!(size(48, 512, 4096), (64, 512));
    assert_eq!(size(80, 512, 4096), (64, 512));
    assert_eq!(size(112, 512, 4096), (128, 512));
    // Too few rows: enlarged, each side rounded up.
    assert_eq!(size(16, 16, 4096), (96, 96));
    assert_eq!(size(64, 64, 4096), (96, 96));
    assert_eq!(size(100, 100, 4096), (96, 96));
    assert_eq!(size(1, 1, 4096), (96, 96));
    assert_eq!(size(32, 256, 4096), (32, 256));
    // Too many: shrunk by the square root of the excess, each side rounded down.
    assert_eq!(size(3840, 2160, 4096), (2720, 1536));
    assert_eq!(size(4032, 3024, 4096), (2336, 1760));
    assert_eq!(size(2048, 2048, 4096), (2048, 2048));
    assert_eq!(size(5000, 20, 4096), (4992, 32));
    assert_eq!(size(1920, 1080, 1024), (1344, 768));
    assert_eq!(size(4032, 3024, 1024), (1152, 864));
    assert_eq!(size(1170, 2532, 1024), (672, 1504));
    assert_eq!(size(1024, 1024, 300), (544, 544));
    // Still too many after that: the longer side cut to the limit (#407). A thin strip, and a
    // small image that the enlarging takes past a small limit.
    assert_eq!(size(16384, 1, 8), (256, 32));
    assert_eq!(size(1, 16384, 64), (32, 2048));
    assert_eq!(size(64, 64, 8), (96, 64));
    for max_rows in [8, 9, 12, 31, 64, 300, 1024, 4096] {
        for w in [1usize, 7, 31, 33, 64, 100, 239, 1000, 5000, 16384] {
            for h in [1usize, 7, 31, 33, 64, 100, 239, 1000, 5000, 16384] {
                let (tw, th) = size(w, h, max_rows);
                let rows = (tw / 32) * (th / 32);
                assert!((1..=max_rows).contains(&rows), "{w} x {h} -> {rows} rows of {max_rows}");
            }
        }
    }
    for (w, h) in [(1usize, 9000usize), (7777, 3), (4096, 4096), (333, 555)] {
        let (tw, th) = size(w, h, 4096);
        assert!(
            tw.is_multiple_of(32) && th.is_multiple_of(32) && tw > 0 && th > 0,
            "{w} x {h} -> {tw} x {th}"
        );
    }
    assert!(matches!(
        target_size(&c, Limits::default(), 0, 5),
        Err(Error::Image { width: 0, height: 5, .. })
    ));
}

/// One gray value per pixel as RGB.
fn gray(values: &[u8]) -> Vec<u8> {
    values.iter().flat_map(|v| [*v; 3]).collect()
}

#[test]
fn the_resize_is_the_bicubic_filter_of_pillow() {
    // Shrinking 4 to 2 widens the filter to two input pixels a unit. The
    // first output pixel has its centre at 1.0 and reads all four inputs at
    // the distances 0.25, 0.25, 0.75 and 1.25 units: weights 0.8671875,
    // 0.8671875, 0.2265625 and -0.0703125, which sum to 1.890625. For the
    // inputs 0, 0, 255, 255 that is 255 * 0.15625 / 1.890625 = 21.07, and the
    // mirror image gives 255 * 1.734375 / 1.890625 = 233.93.
    assert_eq!(resize_bicubic(&gray(&[0, 0, 255, 255]), 4, 1, 2, 1), gray(&[21, 234]));
    assert_eq!(resize_bicubic(&gray(&[0, 0, 255, 255]), 1, 4, 1, 2), gray(&[21, 234]));
    // Enlarging 2 to 4 keeps the filter. Output 0 (centre 0.25) reads the
    // inputs at 0.25 and 1.25: 0.8671875 and -0.0703125, sum 0.796875, so
    // 100 and 200 give (86.71875 - 14.0625) / 0.796875 = 91.18. Output 1
    // (centre 0.75) reads them at 0.25 and 0.75: 0.8671875 and 0.2265625,
    // sum 1.09375, giving (86.71875 + 45.3125) / 1.09375 = 120.71.
    assert_eq!(resize_bicubic(&gray(&[100, 200]), 2, 1, 4, 1), gray(&[91, 121, 179, 209]));
    assert_eq!(resize_bicubic(&gray(&[100, 200]), 1, 2, 1, 4), gray(&[91, 121, 179, 209]));
    // Overshoot is cut to the range of a byte.
    assert_eq!(resize_bicubic(&gray(&[0, 255]), 2, 1, 4, 1), gray(&[0, 53, 202, 255]));
    // The channels are filtered apart, a flat image stays flat, and the same
    // size is a copy.
    let pixels: Vec<u8> = (0..5 * 3 * 3).map(|i| (i * 37 % 251) as u8).collect();
    assert_eq!(resize_bicubic(&pixels, 5, 3, 5, 3), pixels);
    let flat: Vec<u8> = [9u8, 130, 250].repeat(7 * 5);
    assert_eq!(resize_bicubic(&flat, 7, 5, 64, 96), [9u8, 130, 250].repeat(64 * 96));
    let red_only = resize_bicubic(&[10, 0, 0, 200, 0, 0], 2, 1, 4, 1);
    assert_eq!(red_only.iter().step_by(3).count(), 4);
    assert!(red_only.chunks(3).all(|p| p[1] == 0 && p[2] == 0));
}

/// The Lanczos filter (Muse Glimmer's projector) gives Pillow 13's bytes, the columns filtered
/// first as llama.cpp's `resize_pillow` does (`Image.resize` of the width, then of the height,
/// with `Image.LANCZOS`).
#[test]
fn the_lanczos_resize_is_the_filter_of_pillow() {
    let lanczos = |rgb: &[u8], w, h, ow, oh| resize(rgb, w, h, ow, oh, Resample::Lanczos);
    // Shrinking 4 to 2 and 6 to 2, enlarging 2 to 4 and 5, and 8 to 3: the values of Pillow.
    assert_eq!(lanczos(&gray(&[0, 0, 255, 255]), 4, 1, 2, 1), gray(&[18, 237]));
    assert_eq!(lanczos(&gray(&[0, 0, 0, 255, 255, 255]), 6, 1, 2, 1), gray(&[21, 234]));
    assert_eq!(lanczos(&gray(&[100, 200]), 2, 1, 4, 1), gray(&[82, 123, 177, 218]));
    assert_eq!(lanczos(&gray(&[0, 255]), 2, 1, 5, 1), gray(&[0, 22, 128, 233, 255]));
    assert_eq!(
        lanczos(&gray(&[0, 255, 0, 255, 0, 255, 0, 255]), 8, 1, 3, 1),
        gray(&[112, 127, 143])
    );
    assert_eq!(lanczos(&gray(&[100, 200]), 1, 2, 1, 4), gray(&[82, 123, 177, 218]));
    // A colour image of 7 x 5 (Python's `random.seed(3)`, `randrange(256)` per channel) to
    // 3 x 4, and to 12 x 9 by the digest of Pillow's bytes.
    let source: [u8; 105] = [
        121, 66, 189, 242, 33, 6, 240, 132, 119, 98, 240, 243, 203, 77, 118, 77, 199, 7, 32, 81,
        21, 154, 15, 137, 242, 198, 218, 202, 227, 68, 187, 49, 18, 69, 253, 111, 132, 223, 154,
        215, 197, 179, 208, 118, 172, 14, 143, 83, 167, 53, 108, 136, 145, 63, 32, 246, 247, 45,
        176, 34, 210, 77, 10, 150, 218, 212, 60, 22, 23, 193, 169, 142, 120, 18, 158, 3, 39, 55,
        16, 101, 208, 149, 134, 79, 21, 173, 160, 184, 70, 193, 192, 235, 197, 52, 138, 220, 121,
        154, 223, 132, 155, 173, 5, 212, 161,
    ];
    let small: [u8; 36] = [
        206, 79, 113, 181, 166, 135, 91, 149, 67, 179, 120, 145, 132, 178, 84, 137, 208, 126, 122,
        118, 109, 86, 86, 124, 67, 111, 94, 128, 145, 170, 125, 133, 196, 67, 156, 176,
    ];
    assert_eq!(lanczos(&source, 7, 5, 3, 4), small);
    let large = lanczos(&source, 7, 5, 12, 9);
    assert_eq!(&large[..12], &[106, 86, 226, 152, 49, 117, 229, 13, 0, 253, 39, 11]);
    use sha2::Digest as _;
    let digest: String = sha2::Sha256::digest(&large).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, "4b6e7019a5a6ce56ffe55de860799e60d475463769cf01169ccfb5675a5201c9");
    // A flat image stays flat; the same size is a copy.
    let flat: Vec<u8> = [9u8, 130, 250].repeat(7 * 5);
    assert_eq!(lanczos(&flat, 7, 5, 30, 44), [9u8, 130, 250].repeat(30 * 44));
    assert_eq!(lanczos(&source, 7, 5, 7, 5), source);
}

#[test]
fn pixels_are_normalised_in_the_order_of_llama_cpp() {
    let c = real_shape();
    assert_eq!(normalize(&c, &[0, 255, 128]), [-1.0, 1.0, (128.0f32 / 255.0 - 0.5) / 0.5]);
}

#[test]
fn patch_rows_cut_the_image_in_the_mergers_order() {
    let c = real_shape();
    // Four patches by two: one line of two groups.
    let (width, height) = (64, 32);
    let pixels: Vec<f32> = (0..width * height * 3).map(|i| i as f32).collect();
    let (rows, nx, ny) = patch_rows(&c, &pixels, width, height).unwrap();
    assert_eq!((nx, ny, rows.len()), (2, 1, 8 * 768));
    let order = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)];
    for (i, (row, &(py, px))) in rows.as_chunks::<768>().0.iter().zip(&order).enumerate() {
        assert_eq!(patch_position(i, nx), (py, px));
        // Channel by channel, in a channel the patch's pixel rows.
        for (j, v) in row.iter().enumerate() {
            let (channel, ky, kx) = (j / 256, j / 16 % 16, j % 16);
            assert_eq!(
                *v,
                pixels[((py * 16 + ky) * width + px * 16 + kx) * 3 + channel],
                "{i} {j}"
            );
        }
    }
    assert!(patch_rows(&c, &pixels[..48 * 32 * 3], 48, 32).is_err());
    assert!(patch_rows(&c, &pixels[1..], width, height).is_err());
}

// --- a made-up projector ---------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn floats(&mut self, n: u64, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

/// The small made-up projector of `ares_model::synthetic::qwen3vl`: patches of
/// 2 x 2 pixels, width 8, two heads of four values, two blocks, a position
/// table of 4 x 4 and rows of six values, `mm.0` stored as BF16.
fn small() -> GgufBuilder {
    small_with("qwen3vl_merger", true, 2)
}

/// The same shape with other values for three keys.
fn small_with(projector: &str, use_gelu: bool, merge: u32) -> GgufBuilder {
    Projector::new(ProjectorShape {
        projector_type: projector.to_owned(),
        use_gelu,
        merge: merge as usize,
        ..ProjectorShape::small()
    })
    .builder()
}

fn with_small<R>(builder: &GgufBuilder, run: impl FnOnce(&Config, &Weights<'_>) -> R) -> R {
    let dir = TempDir::new("qwen3vl");
    let gguf = Gguf::open(dir.file("mmproj.gguf", &builder.build())).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    let weights = Weights::load(&gguf, &config).unwrap();
    run(&config, &weights)
}

fn load_error(builder: &GgufBuilder) -> Error {
    let dir = TempDir::new("qwen3vl-error");
    let gguf = Gguf::open(dir.file("mmproj.gguf", &builder.build())).unwrap();
    match Config::from_gguf(&gguf).and_then(|c| Weights::load(&gguf, &c).map(|_| ())) {
        Ok(()) => panic!("the projector should have been refused"),
        Err(e) => e,
    }
}

/// Normalised pixels of a `width` x `height` image with no symmetry.
fn pixels(width: usize, height: usize) -> Vec<f32> {
    Lcg(3).floats((width * height * 3) as u64, 2.0)
}

#[test]
fn the_configuration_is_read_and_strict() {
    with_small(&small(), |c, w| {
        assert_eq!((c.patch, c.merge, c.n_embd, c.n_ff, c.n_layer, c.n_head), (2, 2, 8, 12, 2, 2));
        assert_eq!(
            (c.n_out, c.table_side, c.head_dim(), c.align(), c.patch_len()),
            (6, 4, 4, 4, 12)
        );
        assert_eq!((c.mean, c.std, c.eps), ([0.5, 0.4, 0.3], [0.5, 0.25, 0.2], 1e-6));
        assert_eq!(
            (w.blocks.len(), w.mm0.weight.ty(), w.mm2.weight.rows()),
            (2, GgmlType::BF16, 6)
        );
    });
    let unknown = load_error(&small().u32("clip.vision.n_wa_pattern", 8));
    assert!(
        matches!(unknown, Error::File(FileError::UnknownKey { key, .. }) if key == "clip.vision.n_wa_pattern")
    );
    let other = load_error(&small_with("pixtral", true, 2));
    assert!(matches!(other, Error::Kind { key: "clip.projector_type", .. }));
    let relu = load_error(&small_with("qwen3vl_merger", false, 2));
    assert!(matches!(relu, Error::File(FileError::BadKey { key, .. }) if key == "clip.use_gelu"));
    let merge = load_error(&small_with("qwen3vl_merger", true, 3));
    assert!(matches!(merge, Error::Inconsistent { .. }));
    let extra = load_error(&small().tensor_f32("v.blk.0.deepstack.0.weight", &[2], &[0.0; 2]));
    assert!(
        matches!(extra, Error::File(FileError::UnexpectedTensor { name, .. }) if name.contains("deepstack"))
    );
    let shape = load_error(&small().tensor_f32("v.pre_ln.weight", &[8], &[0.0; 8]));
    assert!(matches!(shape, Error::File(FileError::UnexpectedTensor { .. })));
}

#[test]
fn a_position_table_that_overflows_is_refused() {
    let metadata = |image_size: u64, patch: u64, block_count: u64| {
        GgufBuilder::new()
            .str("general.architecture", "clip")
            .str("clip.projector_type", "qwen3vl_merger")
            .bool("clip.use_gelu", true)
            .bool("clip.has_vision_encoder", true)
            .u64("clip.vision.projection_dim", 6)
            .u64("clip.vision.image_size", image_size)
            .u64("clip.vision.patch_size", patch)
            .u64("clip.vision.embedding_length", 8)
            .u64("clip.vision.feed_forward_length", 12)
            .u64("clip.vision.block_count", block_count)
            .u64("clip.vision.attention.head_count", 2)
            .f32("clip.vision.attention.layer_norm_epsilon", 1e-6)
            .f32_array("clip.vision.image_mean", &[0.5, 0.4, 0.3])
            .f32_array("clip.vision.image_std", &[0.5, 0.25, 0.2])
            .u64("clip.vision.spatial_merge_size", 2)
    };
    let refused = |image_size: u64, patch: u64, block_count: u64| {
        let dir = TempDir::new("qwen3vl-size");
        let gguf =
            Gguf::open(dir.file("mmproj.gguf", &metadata(image_size, patch, block_count).build()))
                .unwrap();
        Config::from_gguf(&gguf).unwrap_err()
    };
    // Zero is already refused as a count, before the table is made.
    let e = refused(8, 0, 2);
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, .. }) if key == "clip.vision.patch_size"),
        "{e}"
    );
    // A side that does not fit 32 bits.
    let e = refused((u64::from(u32::MAX) + 1) * 8, 8, 2);
    assert!(
        matches!(&e, Error::Inconsistent { what } if what.contains("position table side")),
        "{e}"
    );
    // A side that fits 32 bits whose row values overflow a usize.
    let e = refused(u64::from(u32::MAX), 1, 2);
    assert!(
        matches!(&e, Error::Inconsistent { what } if what.contains("rows of 8 values overflows")),
        "{e}"
    );
    // A table whose values fit but whose byte size overflows a usize.
    let e = refused(1 << 30, 1, 2);
    assert!(
        matches!(&e, Error::Inconsistent { what } if what.contains("overflows its byte size")),
        "{e}"
    );
    // The block count is bounded like the other architectures.
    let e = refused(8, 2, 4097);
    assert!(
        matches!(&e, Error::File(FileError::BadKey { key, .. }) if key == "clip.vision.block_count"),
        "{e}"
    );
}

#[test]
fn an_image_that_is_not_made_of_merged_patches_is_refused() {
    with_small(&small(), |c, w| {
        let reference = Reference::new(c, w);
        assert!(matches!(reference.encode(&pixels(6, 8), 6, 8), Err(Error::Image { .. })));
        assert!(matches!(reference.encode(&pixels(8, 8)[1..], 8, 8), Err(Error::Image { .. })));
        let rows = reference.encode(&pixels(12, 8), 12, 8).unwrap();
        assert_eq!((rows.nx, rows.ny, rows.width, rows.data.len()), (3, 2, 6, 36));
        assert!(rows.data.iter().all(|v| v.is_finite()));
        // From bytes: 13 x 7 pixels become 12 x 8, and too few rows are enlarged.
        let bytes: Vec<u8> = (0..13 * 7 * 3).map(|i| (i * 29 % 256) as u8).collect();
        let limits = Limits { min_rows: 1, max_rows: 64 };
        let small_rows = reference.encode_rgb(&bytes, 13, 7, limits).unwrap();
        assert_eq!((small_rows.nx, small_rows.ny), (3, 2));
        let more = reference.encode_rgb(&bytes, 13, 7, Limits { min_rows: 20, max_rows: 64 });
        assert!(more.unwrap().data.len() >= 20 * 6);
    });
}

/// The stages of one pass, by stage.
fn trace(reference: &Reference<'_>, width: usize, height: usize) -> Vec<(Stage, Vec<f32>)> {
    let mut stages = Vec::new();
    let rows = reference
        .encode_traced(&pixels(width, height), width, height, &mut |s, v| {
            stages.push((s, v.to_vec()))
        })
        .unwrap();
    assert_eq!(stages.last().unwrap().1, rows.data);
    stages
}

fn stage(stages: &[(Stage, Vec<f32>)], which: Stage) -> &[f32] {
    &stages.iter().find(|(s, _)| *s == which).unwrap().1
}

#[test]
fn the_rows_do_not_depend_on_the_threads() {
    with_small(&small(), |c, w| {
        let one = trace(&Reference::new(c, w).with_threads(1), 12, 16);
        for threads in [2, 5, 64] {
            assert_eq!(trace(&Reference::new(c, w).with_threads(threads), 12, 16), one);
        }
    });
}

/// Where patch `i` of the merger's order lies: (row, column) of the grid of
/// `pw` patches a line.
fn place(i: usize, pw: usize) -> (usize, usize) {
    let (group, dy, dx) = (i / 4, i % 4 / 2, i % 2);
    (2 * (group / (pw / 2)) + dy, 2 * (group % (pw / 2)) + dx)
}

#[test]
fn patches_come_in_the_mergers_order_with_their_positions() {
    with_small(&small(), |c, w| {
        // 12 x 16 pixels: a grid of 6 x 8 patches, not the table's 4 x 4.
        let (width, height, pw, ph) = (12usize, 16usize, 6usize, 8usize);
        let stages = trace(&Reference::new(c, w), width, height);
        let (patches, positioned) =
            (stage(&stages, Stage::Patches), stage(&stages, Stage::Positions));
        let image = pixels(width, height);
        let table = |y: usize, x: usize, ch: usize| f64::from(w.position[(y * 4 + x) * 8 + ch]);
        for i in 0..pw * ph {
            let (row, col) = place(i, pw);
            for ch in 0..8 {
                // The patch as channel, row, column against both kernels.
                let mut sum = 0.0f64;
                for k in 0..12 {
                    let (channel, ky, kx) = (k / 4, k % 4 / 2, k % 2);
                    let pixel = image[((row * 2 + ky) * width + col * 2 + kx) * 3 + channel];
                    let weight = w.patch[0][ch * 12 + k] + w.patch[1][ch * 12 + k];
                    sum += f64::from(pixel) * f64::from(weight);
                }
                let patch = sum as f32 + w.patch_bias[ch];
                assert_eq!(patches[i * 8 + ch], patch, "patch {i} value {ch}");
                // The table read at row * 3 / 7 and col * 3 / 5, bilinearly.
                let (y, x) =
                    (row as f64 * 3.0 / (ph - 1) as f64, col as f64 * 3.0 / (pw - 1) as f64);
                let (y0, x0) = ((y.floor() as usize).min(3), (x.floor() as usize).min(3));
                let (y1, x1) = ((y0 + 1).min(3), (x0 + 1).min(3));
                let (dy, dx) = (y - y0 as f64, x - x0 as f64);
                let position = table(y0, x0, ch) * (1.0 - dx) * (1.0 - dy)
                    + table(y0, x1, ch) * dx * (1.0 - dy)
                    + table(y1, x0, ch) * (1.0 - dx) * dy
                    + table(y1, x1, ch) * dx * dy;
                let got = f64::from(positioned[i * 8 + ch]) - f64::from(patch);
                assert!(
                    (got - position).abs() < 2e-6,
                    "position of patch {i}: {got} vs {position}"
                );
            }
        }
        // A grid of the table's size reads the table itself.
        let stages = trace(&Reference::new(c, w), 8, 8);
        let (patches, positioned) =
            (stage(&stages, Stage::Patches), stage(&stages, Stage::Positions));
        for i in 0..16 {
            let (row, col) = place(i, 4);
            for ch in 0..8 {
                let expected = patches[i * 8 + ch] + w.position[(row * 4 + col) * 8 + ch];
                assert_eq!(positioned[i * 8 + ch], expected);
            }
        }
    });
}

#[test]
fn queries_and_keys_turn_by_row_and_column() {
    with_small(&small(), |c, w| {
        let pw = 6;
        let stages = trace(&Reference::new(c, w), 12, 16);
        let qkv = stage(&stages, Stage::Qkv(1));
        for (rotated, offset) in [(Stage::QueryRotated(1), 0), (Stage::KeyRotated(1), 8)] {
            let rotated = stage(&stages, rotated);
            for i in 0..48 {
                let (row, col) = place(i, pw);
                for head in 0..2 {
                    // A head of four values: pair (0, 2) turns by the row and
                    // pair (1, 3) by the column, both at the first frequency.
                    for (pair, position) in [(0, row), (1, col)] {
                        let at = |k: usize| f64::from(qkv[i * 24 + offset + head * 4 + k]);
                        let (a, b) = (at(pair), at(pair + 2));
                        let (sin, cos) = (position as f64).sin_cos();
                        let got = |k: usize| f64::from(rotated[i * 8 + head * 4 + k]);
                        assert!((got(pair) - (a * cos - b * sin)).abs() < 1e-5, "patch {i}");
                        assert!((got(pair + 2) - (a * sin + b * cos)).abs() < 1e-5, "patch {i}");
                    }
                }
            }
        }
    });
}

#[test]
fn the_fork_arithmetic_rounds_where_llama_cpp_rounds() {
    use ares_model::qwen3vl::reference::{gelu, gelu_fork};
    // The exact GELU against values of the definition.
    assert_eq!(gelu(0.0), 0.0);
    assert!((f64::from(gelu(1.0)) - 0.841_191_990_608_3).abs() < 1e-7);
    assert!((f64::from(gelu(-1.0)) + 0.158_808_009_391_7).abs() < 1e-7);
    assert!((f64::from(gelu(3.0)) - 2.996_362_634_335).abs() < 3e-7);
    // The table: an f16 in, an f16 out, cut at -10 and 10.
    assert_eq!(
        (gelu_fork(-10.0), gelu_fork(-37.5), gelu_fork(10.0), gelu_fork(12.25)),
        (0.0, 0.0, 10.0, 12.25)
    );
    for x in [-9.99f32, -2.3, -0.1, 1e-5, 0.3337, 1.0, 4.4, 9.99] {
        let table = gelu_fork(x);
        assert_eq!(ares_quant::f16_to_f32(ares_quant::f32_to_f16(table)), table);
        let rounded = ares_quant::f16_to_f32(ares_quant::f32_to_f16(x));
        assert!((table - gelu(rounded)).abs() <= 1e-3 * gelu(rounded).abs() + 1e-7, "{x}");
    }
    with_small(&small(), |c, w| {
        let exact = trace(&Reference::new(c, w), 8, 8);
        let fork = trace(&Reference::new(c, w).with_arithmetic(Arithmetic::ForkCpu), 8, 8);
        // Close, and not the same: the pixels, the GELU and the input of the
        // BF16 matrix are rounded.
        let (a, b) = (stage(&exact, Stage::Output), stage(&fork, Stage::Output));
        assert_ne!(a, b);
        let norm = a.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let diff = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>().sqrt();
        assert!(diff / norm < 0.05, "relative difference {}", diff / norm);
        let hidden = stage(&fork, Stage::Gelu(0));
        assert!(hidden.iter().all(|v| ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v)) == *v));
    });
}
