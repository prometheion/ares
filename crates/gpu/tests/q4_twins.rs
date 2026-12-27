//! The plain data of the `qwen4exp` kernels is written twice, in `ares-cuda` and `ares-vulkan`,
//! until it moves into a crate without a backend (#42): the shapes of the indexer and of the
//! n-gram block and the hand-over record agree.

use ares_core::GgmlType;

#[test]
fn the_indexer_shapes_of_both_backends_agree() {
    for (n_head, key_dim, block, top_k, rope_dim) in
        [(4, 128, 4, 2048, 64), (2, 64, 2, 64, 32), (16, 256, 4, 2048, 64)]
    {
        let c = ares_cuda::IndexerShape { n_head, key_dim, block, top_k, rope_dim };
        let v = ares_vulkan::IndexerShape { n_head, key_dim, block, top_k, rope_dim };
        assert_eq!(c.dense_limit(), v.dense_limit());
        assert_eq!(c.blocks_per_entry(), v.blocks_per_entry());
        assert_eq!(c.carry_len(), v.carry_len());
        assert_eq!(c.max_ranges(5), v.max_ranges(5));
        for (cf, vf) in [
            (ares_cuda::KeyFormat::F32, ares_vulkan::KeyFormat::F32),
            (ares_cuda::KeyFormat::F16, ares_vulkan::KeyFormat::F16),
        ] {
            assert_eq!(c.key_slot_bytes(cf), v.key_slot_bytes(vf));
        }
    }
    assert_eq!(ares_cuda::SELECT_MAX_BLOCKS, ares_vulkan::SELECT_MAX_BLOCKS);
    assert_eq!(ares_cuda::SELECT_MAX_PICKS, ares_vulkan::SELECT_MAX_PICKS);
    assert_eq!(ares_cuda::HAND_OVER_MAX_PIECES, ares_vulkan::HAND_OVER_MAX_PIECES);
    assert_eq!(ares_cuda::INDEXER_MAX_KEY_DIM, ares_vulkan::INDEXER_MAX_KEY_DIM);
    assert_eq!(ares_cuda::INDEXER_MAX_QUERY_VALUES, ares_vulkan::INDEXER_MAX_QUERY_VALUES);
    let hand = |r: u32| (r, 2 * r, 3, 4 * r, 5, 6);
    let c: Vec<ares_cuda::ListHandOver> = (0..3)
        .map(|r| {
            let (ranges_off, item_conv, pieces_conv, item_exact, pieces_exact, kv_heads) = hand(r);
            ares_cuda::ListHandOver {
                ranges_off,
                item_conv,
                pieces_conv,
                item_exact,
                pieces_exact,
                kv_heads,
            }
        })
        .collect();
    let v: Vec<ares_vulkan::ListHandOver> = (0..3)
        .map(|r| {
            let (ranges_off, item_conv, pieces_conv, item_exact, pieces_exact, kv_heads) = hand(r);
            ares_vulkan::ListHandOver {
                ranges_off,
                item_conv,
                pieces_conv,
                item_exact,
                pieces_exact,
                kv_heads,
            }
        })
        .collect();
    assert_eq!(ares_cuda::ListHandOver::to_bytes(&c), ares_vulkan::ListHandOver::to_bytes(&v));
}

#[test]
fn the_ngram_shapes_of_both_backends_agree() {
    for ty in [GgmlType::IQ4_NL, GgmlType::Q8_0, GgmlType::BF16, GgmlType::Q5_1] {
        let c = ares_cuda::NgramShape {
            n_stream: 4,
            n_embd: 2048,
            heads: 16,
            row_dim: 128,
            ty,
            factor: 1.0,
            conv_kernel: 4,
            dilation: 3,
        };
        let v = ares_vulkan::NgramShape {
            n_stream: 4,
            n_embd: 2048,
            heads: 16,
            row_dim: 128,
            ty,
            factor: 1.0,
            conv_kernel: 4,
            dilation: 3,
        };
        assert_eq!((c.wide(), c.back(), c.history_len()), (v.wide(), v.back(), v.history_len()));
        assert_eq!(c.table_row_bytes(), v.table_row_bytes());
        assert_eq!(c.fetched_row_bytes(), v.fetched_row_bytes());
    }
}

#[test]
fn a_step_record_marks_a_replay_and_finds_its_tokens_on_both_backends() {
    let segs = [(0u32, 3u32, 1u32, 7i32, false), (3, 2, 0, 0, true)];
    let mut c = ares_cuda::StepRecord::new(
        &segs.map(|(row0, n_rows, slot, pos0, direct)| ares_cuda::Segment {
            row0,
            n_rows,
            slot,
            pos0,
            direct,
        }),
        &[1, 2, 3, 4, 5],
        None,
        &[4],
    )
    .unwrap();
    let mut v = ares_vulkan::StepRecord::new(
        &segs.map(|(row0, n_rows, slot, pos0, direct)| ares_vulkan::Segment {
            row0,
            n_rows,
            slot,
            pos0,
            direct,
        }),
        &[1, 2, 3, 4, 5],
        None,
        &[4],
    )
    .unwrap();
    assert_eq!(c.tokens_offset(), v.tokens_offset());
    assert_eq!(c.mark_replay(0).is_err(), v.mark_replay(0).is_err(), "not direct");
    assert_eq!(c.mark_replay(2).is_err(), v.mark_replay(2).is_err(), "no such segment");
    c.mark_replay(1).unwrap();
    v.mark_replay(1).unwrap();
    assert_eq!(c.as_bytes(), v.as_bytes());
}
