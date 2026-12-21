//! The plain data of the DFlash drafter's kernels is written twice, in `ares-cuda` and
//! `ares-vulkan`, until it moves into a crate without a backend (#42). This holds the twins to
//! each other on the host: the bytes of a sequence and a select record, the ring's slot size and
//! the constants.

#[test]
fn the_plain_data_of_the_dflash_kernels_agrees() {
    assert_eq!(ares_cuda::DFLASH_HEAD_DIM, ares_vulkan::DFLASH_HEAD_DIM);
    assert_eq!(ares_cuda::DFLASH_MAX_BLOCK, ares_vulkan::DFLASH_MAX_BLOCK);
    assert_eq!(ares_cuda::DFLASH_MAX_TOP_K, ares_vulkan::DFLASH_MAX_TOP_K);
    assert_eq!(ares_cuda::DFLASH_MAX_RANK, ares_vulkan::DFLASH_MAX_RANK);

    assert_eq!(ares_cuda::DflashSeq::BYTES, ares_vulkan::DflashSeq::BYTES);
    for (slot, position, from) in
        [(0u32, 0u32, 0u32), (1, 4096, 2048), (7, u32::MAX - 1, 123456), (0x80000000, 65535, 1)]
    {
        let c = ares_cuda::DflashSeq { slot, position, from };
        let v = ares_vulkan::DflashSeq { slot, position, from };
        assert_eq!(c.to_bytes(), v.to_bytes(), "{slot}, {position}, {from}");
    }

    assert_eq!(ares_cuda::DflashSelect::BYTES, ares_vulkan::DflashSelect::BYTES);
    for (newest, record_row, wanted, place) in
        [(0u32, u32::MAX, 0u32, 0u32), (151665, 42, 7, 3), (u32::MAX, 0, 16, 1000), (1, 2, 3, 4)]
    {
        let c = ares_cuda::DflashSelect { newest, record_row, wanted, place };
        let v = ares_vulkan::DflashSelect { newest, record_row, wanted, place };
        assert_eq!(c.to_bytes(), v.to_bytes(), "{newest}, {record_row}, {wanted}, {place}");
    }

    assert_eq!(ares_cuda::DflashTreeNode::BYTES, ares_vulkan::DflashTreeNode::BYTES);
    for (token, parent, depth, chance) in
        [(0u32, -2i32, 0u32, 0.0f32), (151665, -1, 1, 0.25), (17, 3, 4, 0.999999)]
    {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&token.to_le_bytes());
        bytes[4..8].copy_from_slice(&parent.to_le_bytes());
        bytes[8..12].copy_from_slice(&depth.to_le_bytes());
        bytes[12..16].copy_from_slice(&chance.to_bits().to_le_bytes());
        let c = ares_cuda::DflashTreeNode::from_bytes(&bytes);
        let v = ares_vulkan::DflashTreeNode::from_bytes(&bytes);
        assert_eq!(
            (c.token, c.parent, c.depth, c.chance.to_bits()),
            (v.token, v.parent, v.depth, v.chance.to_bits()),
            "{token}, {parent}, {depth}, {chance}"
        );
    }

    for (layers, cells, kv) in
        [(1u32, 1u32, 128u32), (2, 8, 128), (5, 4096, 1024), (2, 2048, 1024), (16, 17, 130)]
    {
        assert_eq!(
            ares_cuda::Ring::slot_bytes(layers, cells, kv),
            ares_vulkan::Ring::slot_bytes(layers, cells, kv),
            "Ring of {layers} layers, {cells} cells, {kv} values"
        );
    }
}
