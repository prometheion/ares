//! The plain data of the expert kernels is written twice, in `ares-cuda` and `ares-vulkan`,
//! until it moves into a crate without a backend (#42). This holds the twins to each other on
//! the host: the sizes and offsets of a shape, the host share, the entries of the pruning table
//! and the reading of a route record and of a list of predicted experts.

use ares_core::{Activation, BiasOn, ExpertForm, GgmlType, RouterForm, Score};

/// Qwen4's form, Mistral 5 Nano's and DeepSeek-V4.1's.
fn forms() -> [ExpertForm; 3] {
    let router = |score, scale, floor| RouterForm { score, bias_on: BiasOn::Score, scale, floor };
    [
        ExpertForm::PLAIN,
        ExpertForm {
            router: router(Score::Sigmoid, 3.16, 1e-20),
            activation: Activation::SquaredRelu { bound: 16.0 },
            router_width: Some(3072),
        },
        ExpertForm {
            router: router(Score::SqrtSoftplus, 1.5, 1e-20),
            activation: Activation::SwiGlu { clamp: Some(10.0) },
            router_width: None,
        },
    ]
}

fn shapes() -> Vec<(ares_cuda::ExpertShape, ares_vulkan::ExpertShape)> {
    let mut out = Vec::new();
    let widths = [(2560, 640, 512, 10), (2048, 512, 256, 8), (512, 128, 96, 4), (256, 64, 48, 3)];
    for gate_ty in ares_cuda::ExpertShape::types() {
        for down_ty in [GgmlType::Q2_0, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::BF16, gate_ty] {
            for ((n_embd, n_ff, n_experts, top_k), form) in
                widths.into_iter().flat_map(|w| forms().map(|f| (w, f)))
            {
                out.push((
                    ares_cuda::ExpertShape {
                        n_embd,
                        n_ff,
                        n_experts,
                        top_k,
                        gate_ty,
                        down_ty,
                        form,
                    },
                    ares_vulkan::ExpertShape {
                        n_embd,
                        n_ff,
                        n_experts,
                        top_k,
                        gate_ty,
                        down_ty,
                        form,
                    },
                ));
            }
        }
    }
    out
}

#[test]
fn the_shapes_of_both_backends_agree() {
    let cuda: Vec<GgmlType> = ares_cuda::ExpertShape::types().collect();
    let vulkan: Vec<GgmlType> = ares_vulkan::ExpertShape::types().collect();
    let (mut a, mut b) = (cuda.clone(), vulkan.clone());
    a.sort_by_key(|t| t.name());
    b.sort_by_key(|t| t.name());
    assert_eq!(a, b, "the same weight types");
    for (c, v) in shapes() {
        assert_eq!(c.check().is_ok(), v.check().is_ok(), "{c:?}");
        assert_eq!(c.pair_rows(), v.pair_rows());
        assert_eq!(c.pair_bytes(), v.pair_bytes());
        assert_eq!(c.down_bytes(), v.down_bytes());
        assert_eq!(c.expert_bytes(), v.expert_bytes());
        assert_eq!(c.up_offset(), v.up_offset());
        assert_eq!(c.down_offset(), v.down_offset());
        assert_eq!(c.slot_bytes(), v.slot_bytes());
        assert_eq!(c.router_bytes(), v.router_bytes());
        for rows in [1, 3, 8] {
            assert_eq!(c.record_bytes(rows), v.record_bytes(rows));
            assert_eq!(c.host_share_bytes(rows), v.host_share_bytes(rows));
            assert_eq!(c.logits_bytes(rows), v.logits_bytes(rows));
            assert_eq!(c.predict_list_bytes(rows), v.predict_list_bytes(rows));
            assert_eq!(c.hidden_bytes(rows), v.hidden_bytes(rows));
        }
    }
    for (c, v) in shapes() {
        assert_eq!(c.check_rows().is_ok(), v.check_rows().is_ok(), "{c:?}");
        for rows in [1, 100, 129, 4096] {
            for tile in ares_cuda::ROWS_TILES {
                assert_eq!(c.rows_plan_bytes(rows, tile), v.rows_plan_bytes(rows, tile));
            }
            assert_eq!(c.rows_hidden_bytes(rows), v.rows_hidden_bytes(rows));
            assert_eq!(c.rows_sum_bytes(rows), v.rows_sum_bytes(rows));
            // The pipeline sizes the activations with CUDA's shape: Vulkan's dense rows fit.
            assert!(c.rows_activation_bytes(rows) >= v.rows_activation_bytes(rows));
        }
    }
    assert_eq!(ares_cuda::ROWS_TILES, ares_vulkan::ROWS_TILES);
    assert_eq!(ares_cuda::EXPERT_MAX_EXPERTS, ares_vulkan::EXPERT_MAX_EXPERTS);
    assert_eq!(ares_cuda::EXPERT_MAX_K, ares_vulkan::EXPERT_MAX_K);
}

#[test]
fn the_host_share_and_the_pruning_table_agree() {
    use ares_cuda::HostShare as C;
    use ares_vulkan::HostShare as V;
    assert_eq!(
        (C::MAX_GROUPS, C::DONE_OFFSET, C::SUM_OFFSET),
        (V::MAX_GROUPS, V::DONE_OFFSET, V::SUM_OFFSET)
    );
    for token in [0, 7, u32::MAX - 1] {
        assert_eq!(C::mark(token), V::mark(token));
    }
    assert_eq!(C::claim_offset(9), V::claim_offset(9));
    for (expert, closeness, scale) in [(3u16, 0.0f32, 1.0f32), (511, 0.7, -0.25), (9, 1.5, 2.0)] {
        assert_eq!(
            ares_cuda::NearEntry { expert, closeness, scale }.to_bytes(),
            ares_vulkan::NearEntry { expert, closeness, scale }.to_bytes()
        );
    }
}

#[test]
fn a_record_and_a_list_read_the_same_on_both_backends() {
    let (top_k, rows) = (3u32, 2u32);
    let shape = ares_cuda::ExpertShape {
        n_embd: 512,
        n_ff: 128,
        n_experts: 96,
        top_k,
        gate_ty: GgmlType::IQ2_S,
        down_ty: GgmlType::Q2_0,
        form: ares_cuda::ExpertForm::PLAIN,
    };
    let mut bytes: Vec<u8> =
        (0..shape.record_bytes(rows) as usize).map(|i| (i * 37 % 251) as u8).collect();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    bytes[12..16].copy_from_slice(&(top_k * rows).to_le_bytes());
    let c = ares_cuda::RouteRecord::parse(&bytes, top_k, rows).unwrap();
    let v = ares_vulkan::RouteRecord::parse(&bytes, top_k, rows).unwrap();
    assert_eq!((c.token(), c.n_groups(), c.n_missing()), (v.token(), v.n_groups(), v.n_missing()));
    for row in 0..rows as usize {
        assert!(c.ids(row).eq(v.ids(row)));
        assert!(c.weights(row).map(f32::to_bits).eq(v.weights(row).map(f32::to_bits)));
    }
    for (a, b) in c.groups().zip(v.groups()) {
        assert_eq!((a.expert, a.slot, a.rows), (b.expert, b.slot, b.rows));
        assert_eq!(a.weight.map(f32::to_bits), b.weight.map(f32::to_bits));
    }
    let list: Vec<u8> = [5u32, 2, 17, 4].iter().flat_map(|w| w.to_le_bytes()).collect();
    let c = ares_cuda::PredictedList::parse(&list, 5).unwrap();
    let v = ares_vulkan::PredictedList::parse(&list, 5).unwrap();
    assert!(c.experts().eq(v.experts()));
}

#[test]
fn the_expert_choices_of_both_backends_agree() {
    let (c, v) = (ares_cuda::ExpertChoice::DEFAULT, ares_vulkan::ExpertChoice::DEFAULT);
    assert_eq!((c.gate_up_w4, c.down_rows, c.measured), (v.gate_up_w4, v.down_rows, v.measured));
    assert_eq!((c.gate_up_us, c.down_us), (v.gate_up_us, v.down_us));
}
