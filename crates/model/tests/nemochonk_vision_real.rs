//! The real Mistral 5 Nano projector file's header (`mmproj-BF16.gguf`):
//! every size of its keys and every tensor by role. The file is 3.4 GB and not
//! in the repository; the test says it skips unless `ARES_TEST_MISTRAL5_MMPROJ`
//! names it. Only the header and the small tensors the configuration is read
//! from are read; the file is mapped read-only and never changed.

use ares_gguf::Gguf;
use ares_model::nemochonk::vision::config::Config;
use ares_model::nemochonk::vision::plan::{MatrixTypes, Plan, ScratchPlan};
use ares_model::nemochonk::vision::weights::Weights;
use common::helpers::env_path;

mod common;

#[test]
fn the_real_header_has_every_size_of_the_projector() {
    let Some(path) = env_path("ARES_TEST_MISTRAL5_MMPROJ") else { return };
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    assert_eq!(
        (c.patch, c.merge, c.n_embd, c.n_ff, c.n_layer, c.n_head),
        (14, 2, 2048, 6144, 30, 16)
    );
    assert_eq!((c.head_dim(), c.patch_len(), c.align(), c.merged_width()), (128, 588, 28, 8192));
    assert_eq!((c.n_adapter, c.n_out), (3072, 3072));
    assert_eq!((c.image_size, c.longest_edge), (1540, 1540));
    assert_eq!(c.rope_base, 10000.0);
    assert!((c.eps - 1e-5).abs() < 1e-12, "{}", c.eps);
    for (got, want) in c.mean.iter().zip([0.481_454_67f32, 0.457_827_5, 0.408_210_72]) {
        assert!((got - want).abs() < 1e-6, "mean {got} vs {want}");
    }
    for (got, want) in c.std.iter().zip([0.268_629_55f32, 0.261_302_6, 0.275_777_1]) {
        assert!((got - want).abs() < 1e-6, "std {got} vs {want}");
    }
    assert_eq!((c.pre_ln, c.post_ln), (true, false));

    let w = Weights::load(&gguf, &c).unwrap();
    assert_eq!(w.blocks.len(), 30);
    assert_eq!(w.input_norm.len(), 2048);
    assert_eq!(w.patch.len(), 588 * 2048);
    assert_eq!((w.patch_merger.cols(), w.patch_merger.rows()), (8192, 2048));
    assert_eq!(w.patch_merger.ty(), ares_core::GgmlType::F32);
    let first = &w.blocks[0];
    assert_eq!((first.q.cols(), first.q.rows()), (2048, 2048));
    assert_eq!((first.up.cols(), first.up.rows()), (2048, 6144));
    assert_eq!((first.gate.cols(), first.gate.rows()), (2048, 6144));
    assert_eq!((first.down.cols(), first.down.rows()), (6144, 2048));
    assert_eq!(first.q.ty(), ares_core::GgmlType::BF16);
    assert_eq!((w.mm[0].cols(), w.mm[0].rows()), (2048, 3072));
    assert_eq!((w.mm[1].cols(), w.mm[1].rows()), (3072, 3072));
    assert_eq!(w.img_break.len(), 3072);

    let types = MatrixTypes::of(&w);
    for (layout, patch_in, down_in) in [
        (ares_model::qwen3vl::Layout::of::<ares_gpu::Cuda>(), 608u32, 6144u32),
        (ares_model::qwen3vl::Layout::of::<ares_gpu::Vulkan>(), 640, 6144),
    ] {
        let plan = Plan::new(&c, &types, &layout).unwrap();
        assert_eq!(plan.patch_inputs(), patch_in, "{}", layout.backend);
        assert_eq!(plan.block_inputs(), 2048);
        assert_eq!(plan.down_inputs(), down_in);
        assert_eq!(plan.merger_inputs(), 8192);
        assert_eq!(plan.merger_out_inputs(), 2048);
        assert_eq!(plan.gelu_inputs(), 3072);
        let units = plan.units();
        assert_eq!(units.len(), 1 + 30 + 3);
        assert!(units[0].bytes <= plan.slot_bytes());
        for unit in &units[1..=30] {
            let ares_model::nemochonk::vision::plan::UnitKind::Block(l, b) = &unit.kind else {
                panic!("a block")
            };
            assert!((0..30).contains(l));
            assert_eq!(b.q.n_in, 2048);
            assert_eq!(b.down.n_in, down_in);
            assert_eq!(b.q.n_out, 2048);
            assert_eq!(b.gate.n_out, 6144);
        }
        assert_eq!(plan.slot_bytes(), units[1].bytes, "a block is the slot");
        let scratch = ScratchPlan::new(&c, &plan, &layout, 3025, 3079);
        eprintln!(
            "{}: image {}, slot {}, scratch {} MiB at 55 x 55 cells",
            layout.backend,
            plan.image_bytes(),
            plan.slot_bytes(),
            scratch.bytes >> 20
        );
        let regions = [
            &scratch.x,
            &scratch.heads,
            &scratch.attended,
            &scratch.act,
            &scratch.wide,
            &scratch.act_ff,
            &scratch.y,
            &scratch.places,
            &scratch.gather,
            &scratch.row_index,
        ];
        for (i, a) in regions.iter().enumerate() {
            assert!(a.end <= scratch.bytes);
            assert!(regions[i + 1..].iter().all(|b| b.end <= a.start || b.start >= a.end));
        }
    }
}
