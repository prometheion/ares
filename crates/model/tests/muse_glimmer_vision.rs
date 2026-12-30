//! Muse Glimmer's projector (`muse-glimmer-1.5`) on the host: its configuration, the size rule,
//! the order of the patches, the layout of its weights on a device, and the reference pass on a
//! small made-up projector. Nothing here needs a file or a device.

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::muse_glimmer::vision::plan::{MatrixTypes, Plan, ScratchPlan, UnitKind};
use ares_model::muse_glimmer::vision::synthetic::{Shape, Synthetic};
use ares_model::muse_glimmer::vision::{
    Config, Order, Reference, Stage, Weights, half_around, target_size,
};
use ares_model::qwen3vl::Layout;
use ares_model::vision::{self, Kind};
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
    let dir = TempDir::new("glimmer-vision");
    let gguf = Gguf::open(dir.file("mmproj.gguf", &bytes)).expect("a GGUF");
    File { gguf, _dir: dir }
}

/// The real projector's shape (`mmproj-Muse-Glimmer-1.5-30B-*.gguf`).
fn real() -> Config {
    Config {
        patch: 14,
        merge: 2,
        n_embd: 1536,
        n_ff: 8960,
        n_layer: 50,
        n_head: 16,
        eps: 1e-5,
        mean: [0.5; 3],
        std: [0.5; 3],
        n_out: 6656,
        n_adapter: 4096,
        table_side: 32,
    }
}

#[test]
fn the_configuration_is_read_from_the_metadata_and_the_tables() {
    let gguf = open(Synthetic::small(1).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let s = Shape::small();
    assert_eq!(
        (c.patch, c.merge, c.n_embd, c.n_ff, c.n_layer, c.n_head),
        (s.patch, 2, s.n_embd, s.n_ff, s.n_layer, s.n_head)
    );
    assert_eq!((c.n_adapter, c.n_out, c.table_side, c.window()), (10, 6, 4, 4));
    assert_eq!((c.mean, c.std, c.eps), (s.mean, s.std, s.eps));
    // Every fourth block and the last attend over the whole image.
    assert_eq!(
        (0..5).map(|l| c.is_global(l)).collect::<Vec<_>>(),
        [false, false, false, true, true]
    );
    assert_eq!((0..50).filter(|&l| real().is_global(l)).count(), 13);
    Weights::load(&gguf, &c).unwrap();
    assert_eq!(vision::kind_of(&gguf), Ok(Kind::MuseGlimmer));
    let qwen = ares_model::synthetic::qwen3vl::Synthetic::small(1).bytes();
    assert_eq!(vision::kind_of(&open(qwen)), Ok(Kind::Qwen3vl));
}

/// A key the pass does not know, another projector type, a tensor too many or of another shape
/// are refused by name.
#[test]
fn a_file_of_another_shape_is_refused_by_name() {
    let error = |b: ares_gguf::GgufBuilder| {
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
        small
            .builder_except(&["clip.vision.projector_type"])
            .str("clip.vision.projector_type", "muse-glimmer"),
    );
    assert!(e.contains("muse-glimmer-1.5"), "{e}");
    let e = error(small.builder().tensor_f32("v.patch_embd.bias", &[8], &[0.0; 8]));
    assert!(e.contains("v.patch_embd.bias"), "{e}");
    let e = error(
        small
            .builder_except(&["clip.vision.spatial_merge_size"])
            .u32("clip.vision.spatial_merge_size", 3),
    );
    assert!(e.contains("2 x 2"), "{e}");
    let gguf = open(
        small
            .builder_except(&["clip.vision.projector_type"])
            .str("clip.vision.projector_type", "pixtral")
            .build(),
    );
    let why = vision::kind_of(&gguf).unwrap_err();
    assert!(why.contains("pixtral") && why.contains("muse-glimmer-1.5"), "{why}");
}

/// The size rule of llama.cpp's `muse_glimmer_grid_size` (transformers'
/// `get_aspect_ratio_preserving_size`), its values computed by a transcript of it in Python.
#[test]
fn the_size_rule_gives_the_sizes_of_llama_cpp() {
    let c = real();
    let size = |w, h, max| target_size(&c, max, w, h).unwrap();
    assert_eq!(size(640, 480, 1024), (644, 476));
    assert_eq!(size(4000, 3000, 1024), (1008, 756));
    assert_eq!(size(1000, 100, 1024), (1008, 112));
    // A tie in the ratio goes to the larger size: 2 x 2 cells, not 1 x 1.
    assert_eq!(size(30, 30, 1024), (56, 56));
    assert_eq!(size(10, 1000, 1024), (28, 1008));
    assert_eq!(size(896, 896, 1024), (896, 896));
    assert_eq!(size(1920, 1080, 4096), (1932, 1092));
    assert_eq!(size(1, 1, 8), (28, 28));
    assert_eq!(size(5000, 20, 1024), (5012, 28));
    assert_eq!(size(448, 336, 1024), (448, 336));
    // Scaled to 64 cells: 38.6 x 1.66, of which 38 x 1 is the closest.
    assert_eq!(size(300, 7000, 64), (28, 1064));
    assert!(target_size(&c, 1024, 0, 10).is_err());
    for (w, h) in [(640, 480), (4000, 3000), (123, 4567), (3333, 17)] {
        let (tw, th) = size(w, h, 1024);
        assert!(tw % 28 == 0 && th % 28 == 0);
        assert!((tw / 28) * (th / 28) <= 1024, "{w} x {h}");
    }
}

/// A strip thinner than one cell once scaled fits no size of whole cells. llama.cpp rounds both
/// sides, which at a small limit is more rows than the limit (16384 x 56 at 256 becomes 274
/// rows there); here the long side is cut to the limit, so that the tower's scratch holds it.
#[test]
fn a_thin_strip_keeps_to_the_limit_of_rows() {
    let c = real();
    let size = |w, h, max| target_size(&c, max, w, h).unwrap();
    assert_eq!(size(16384, 56, 256), (256 * 28, 28));
    assert_eq!(size(56, 16384, 256), (28, 256 * 28));
    assert_eq!(size(16384, 28, 256), (256 * 28, 28));
    assert_eq!(size(16384, 1, 8), (8 * 28, 28));
    assert_eq!(size(300, 20, 8), (8 * 28, 28));
    // A strip of 112 cells at 64, and one that fits as it is.
    assert_eq!(size(16384, 84, 64), (64 * 28, 28));
    assert_eq!(size(16384, 1, 1024), (586 * 28, 28));
    for max in [8, 64, 256, 585, 1024, 4096] {
        for short in [1, 14, 27, 28, 56, 84, 336] {
            for (w, h) in [(16384, short), (short, 16384), (9999, short)] {
                let (tw, th) = size(w, h, max);
                let rows = (tw / 28) * (th / 28);
                assert!(rows >= 1 && rows <= max, "{w} x {h} at {max}: {rows} rows");
            }
        }
    }
}

/// The windows of a grid are ranges of the tower's rows: windows row by row, patches row by row
/// inside one, those at the edges cut; the gather puts every patch back into its merged row.
#[test]
fn the_tower_s_order_makes_every_window_a_range() {
    let order = Order::new(6, 4, 4);
    assert_eq!(order.windows, [0..16, 16..24]);
    let place = |i: usize| order.places[i];
    assert_eq!((place(0), place(3), place(4), place(15)), ((0, 0), (3, 0), (0, 1), (3, 3)));
    assert_eq!((place(16), place(17), place(18), place(23)), ((4, 0), (5, 0), (4, 1), (5, 3)));
    // Merged row (1, 0) is the patches (2, 0), (3, 0), (2, 1), (3, 1); row (2, 1) those of the
    // second window.
    assert_eq!(&order.gather[4..8], &[2, 3, 6, 7]);
    assert_eq!(&order.gather[20..24], &[20, 21, 22, 23]);
    let order = Order::new(10, 6, 4);
    let sizes: Vec<usize> = order.windows.iter().map(|w| w.len()).collect();
    assert_eq!(sizes, [16, 16, 8, 8, 8, 4]);
    assert_eq!(order.n_rows(), 15);
    let mut seen = order.gather.clone();
    seen.sort();
    assert_eq!(seen, (0..60).collect::<Vec<u32>>(), "the gather takes every patch once");
    for (o, cell) in order.gather.chunks(4).enumerate() {
        let (ox, oy) = ((o % 5) as u32, (o / 5) as u32);
        let want = [
            (2 * ox, 2 * oy),
            (2 * ox + 1, 2 * oy),
            (2 * ox, 2 * oy + 1),
            (2 * ox + 1, 2 * oy + 1),
        ];
        let got: Vec<(u32, u32)> = cell.iter().map(|&r| order.places[r as usize]).collect();
        assert_eq!(got, want, "merged row {o}");
    }
}

/// ggml's bilinear resize at half cells: the table itself at its own size, the edges held.
#[test]
fn the_positions_are_resized_at_half_cells() {
    for i in 0..32 {
        assert_eq!(half_around(i, 32, 32), (i, (i + 1).min(31), 0.0));
    }
    // 64 cells over 32: 0.5 / 2 - 0.5 = -0.25 holds the first cell; at the last the weight
    // stays, of the same cell twice.
    assert_eq!(half_around(0, 64, 32), (0, 0, 0.0));
    assert_eq!(half_around(1, 64, 32), (0, 1, 0.25));
    assert_eq!(half_around(63, 64, 32), (31, 31, 0.25));
    // 16 over 32: (i + 0.5) * 2 - 0.5.
    assert_eq!(half_around(3, 16, 32), (6, 7, 0.5));
}

/// The real projector's layout on both backends: the patch matrix gets zero columns to the
/// backend's step, nothing else does; a block of the Q4_K_M file is a slot and every unit fits
/// it; the adapter's parts cover their matrices; the image is the file's tensors less the
/// second patch kernel.
#[test]
fn the_real_projector_streams_units_no_larger_than_a_block() {
    let c = real();
    use GgmlType::{BF16, Q4_1, Q8_0};
    let types =
        MatrixTypes { blocks: vec![[Q4_1, Q4_1, Q8_0, Q4_1, Q4_1, Q8_0]; 50], mm: [BF16; 3] };
    for (layout, patch_in) in
        [(Layout::of::<ares_gpu::Cuda>(), 608), (Layout::of::<ares_gpu::Vulkan>(), 640)]
    {
        let plan = Plan::new(&c, &types, &layout).unwrap();
        assert_eq!(plan.patch_inputs(), patch_in, "{}", layout.backend);
        assert_eq!((plan.down_inputs(), plan.adapter_inputs()), (8960, 4096));
        let units = plan.units();
        assert!(matches!(units[0].kind, UnitKind::Stem(_)));
        let block = units[1].bytes;
        let q4 = |cols: u64, rows: u64| cols / 32 * 20 * rows;
        let q8 = |cols: u64, rows: u64| cols / 32 * 34 * rows;
        let matrices = 3 * q4(1536, 1536) + q8(1536, 1536) + q4(1536, 8960) + q8(8960, 1536);
        assert!(block >= matrices && block < matrices + 128 * 1024, "{block}");
        assert_eq!(plan.slot_bytes(), block);
        let mut rows = [0u32; 3];
        for unit in &units[51..] {
            let UnitKind::Adapter(p) = &unit.kind else { panic!("{:?}", unit.kind) };
            assert_eq!(p.rows.start, rows[p.stage], "parts in order");
            rows[p.stage] = p.rows.end;
            assert!(unit.bytes <= plan.slot_bytes());
            assert_eq!(p.post_ln.is_some(), p.stage == 0 && p.rows.start == 0);
        }
        assert_eq!(rows, [4096, 4096, 6656]);
        // 1664293824 bytes of the file, of which the header and the second kernel (3.6 MB)
        // are not in the image.
        let image = plan.image_bytes();
        assert!(image > 1_655_000_000 && image < 1_664_293_824, "{image}");
        // The scratch of 1024 rows (the default) and of 4096: what grows with the patches,
        // and a group's work (2048 patches), of which the up product's 8960 columns in `f32`
        // are the most (70 MiB).
        let small = ScratchPlan::new(&c, &plan, &layout, 1024);
        let large = ScratchPlan::new(&c, &plan, &layout, 4096);
        eprintln!(
            "{}: scratch {} MiB at 1024 rows, {} at 4096",
            layout.backend,
            small.bytes >> 20,
            large.bytes >> 20
        );
        assert!(small.bytes < 220 << 20 && large.bytes < 480 << 20, "{small:?} {large:?}");
    }
}

/// `mm.0` is written with its columns in the device's order of a merged row (the four patch
/// rows side by side), from the file's order (channel by channel).
#[test]
fn the_first_adapter_matrix_reads_the_patch_rows_side_by_side() {
    let gguf = open(Synthetic::small(3).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let plan = Plan::new(&c, &MatrixTypes::of(&w), &Layout::of::<ares_gpu::Cuda>()).unwrap();
    let unit = plan
        .units()
        .iter()
        .find(|u| matches!(&u.kind, UnitKind::Adapter(p) if p.stage == 0))
        .unwrap();
    let UnitKind::Adapter(part) = &unit.kind else { unreachable!() };
    let mut bytes = vec![0u8; unit.bytes as usize];
    plan.write_unit(&c, &w, unit, &mut bytes);
    let m = &part.matrix;
    assert_eq!((m.ty, m.n_in, m.n_out, m.row_bytes()), (GgmlType::BF16, 32, 10, 64));
    let n = c.n_embd;
    let value = |row: &[u8], j: usize| u16::from_le_bytes([row[2 * j], row[2 * j + 1]]);
    for r in 0..10 {
        let ours = &bytes[m.at as usize + r * 64..m.at as usize + (r + 1) * 64];
        let file = w.mm[0].row_bytes(r);
        for s in 0..4 {
            for ch in 0..n {
                assert_eq!(
                    value(ours, s * n + ch),
                    value(file, ch * 4 + s),
                    "row {r}, patch {s}, channel {ch}"
                );
            }
        }
    }
}

/// The pixels of a picture of `w` x `h` patches of the small projector (2 x 2 pixels each),
/// normalised values from a seed.
fn pixels(w: usize, h: usize, seed: u64) -> Vec<f32> {
    let mut rng = ares_testing::Rng(seed);
    (0..w * h * 4 * 3).map(|_| rng.unit()).collect()
}

/// The reference's rows do not depend on its threads, and a sparse block reads only its
/// window: a change of one window's pixels changes the other window's rows only from the first
/// global block (the fourth) on.
#[test]
fn a_sparse_block_attends_inside_its_window() {
    let gguf = open(Synthetic::small(4).bytes());
    let c = Config::from_gguf(&gguf).unwrap();
    let w = Weights::load(&gguf, &c).unwrap();
    let r = Reference::new(&c, &w);
    // 8 x 4 patches: two windows of 4 x 4, rows 0..16 and 16..32.
    let (width, height) = (16, 8);
    let a = pixels(8, 4, 5);
    let mut b = a.clone();
    // A pixel of patch (6, 1), in the second window.
    let at = (2 * width + 13) * 3;
    b[at] = -b[at] + 0.5;
    let trace = |pixels: &[f32]| {
        let mut stages = Vec::new();
        let rows = r.encode_traced(pixels, width, height, &mut |stage, values| {
            if let Stage::Block(l) = stage {
                stages.push((l, values.to_vec()));
            }
        });
        (rows.unwrap(), stages)
    };
    let ((rows_a, blocks_a), (rows_b, blocks_b)) = (trace(&a), trace(&b));
    let e = c.n_embd;
    for ((l, x), (_, y)) in blocks_a.iter().zip(&blocks_b) {
        let first_window_same = x[..16 * e] == y[..16 * e];
        assert_eq!(first_window_same, *l < 3, "block {l}");
        assert_ne!(x[16 * e..], y[16 * e..], "block {l}: the window that changed");
    }
    assert_eq!((rows_a.nx, rows_a.ny, rows_a.width), (4, 2, 6));
    assert_ne!(rows_a.data, rows_b.data);
    let one = r.with_threads(1).encode(&a, width, height).unwrap();
    assert_eq!(one.data, rows_a.data, "the rows do not depend on the threads");
    assert!(rows_a.data.iter().all(|v| v.is_finite()));
}

/// The projector as a model serves it: the size rule with its default of 1024 rows, the
/// Lanczos stretch, the name, consecutive positions, the markers.
#[test]
fn the_projector_prepares_an_image_with_its_rule_and_its_markers() {
    let dir = TempDir::new("glimmer-projector");
    let path = dir.file("mmproj.gguf", &Synthetic::small(6).bytes());
    let layout = Layout::of::<ares_gpu::Cuda>();
    let projector =
        vision::Projector::open(Gguf::open(&path).unwrap(), None, vision::Home::Ram, layout)
            .unwrap();
    assert_eq!(projector.kind(), Kind::MuseGlimmer);
    assert_eq!(projector.rows(), (1, 1024));
    assert_eq!(projector.markers(), vision::MUSE_GLIMMER_MARKERS);
    assert_eq!(projector.n_out(), 6);
    // Cells of 4 x 4 pixels: 40 x 30 pixels are 10 x 7.5 cells; 7 / 10 and 8 / 10 are as far
    // from 0.75, and the larger is taken: 40 x 32 pixels.
    let rgb: Vec<u8> = (0..40 * 30 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let rgb = std::sync::Arc::new(rgb);
    let image = projector.prepare(&rgb, 40, 30).unwrap();
    assert_eq!((image.width, image.height, image.nx, image.ny), (40, 32, 10, 8));
    assert_eq!(image.pixels.bytes(), 40 * 32 * 3);
    assert_eq!(projector.grid(40, 30).unwrap(), (10, 8));
    assert_eq!(image.positions, ares_runtime::ImagePositions::Sequential);
    assert_eq!(image.advance(), 80);
    let again = projector.prepare(&rgb, 40, 30).unwrap();
    assert_eq!(again.name, image.name);
    assert!(projector.prepare(&rgb, 41, 30).is_err(), "pixels of another size");
}
