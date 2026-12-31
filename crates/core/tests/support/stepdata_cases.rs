// The bytes of the plain data of a step, shared by the golden tests of `ares-cuda` and
// `ares-vulkan`. The including test imports its own crate's names first.

use ares_core::GgmlType;
use ares_sampler::{Logprobs, Mirostat, Order, Stage, SampleParams, SampleRow};

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, value: f32) {
    put_u32(out, value.to_bits());
}

fn put_ptr(out: &mut Vec<u8>, ptr: DevicePtr) {
    put_u64(out, ptr.as_raw());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_u64(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    put_bytes(out, text.as_bytes());
}

fn put_bool(out: &mut Vec<u8>, value: bool) {
    out.push(u8::from(value));
}

fn put_err<T, E: std::fmt::Display>(out: &mut Vec<u8>, result: std::result::Result<T, E>) {
    let message = result.err().expect("an error").to_string();
    put_str(out, &message);
}

fn seg(row0: u32, n_rows: u32, slot: u32, pos0: i32, direct: bool) -> Segment {
    Segment { row0, n_rows, slot, pos0, direct }
}

fn push_dims(out: &mut Vec<u8>, dims: StepDims) {
    put_u32(out, dims.n_rows);
    put_u32(out, dims.n_segs);
    put_u32(out, dims.max_seg_rows);
    put_u32(out, dims.n_out);
}

fn push_record(out: &mut Vec<u8>, record: &StepRecord) {
    push_dims(out, record.dims());
    put_u32(out, record.tokens_offset());
    put_bytes(out, record.as_bytes());
}

fn push_segment_fields(out: &mut Vec<u8>, record: &StepRecord, segment: usize) {
    match record.segment(segment) {
        Ok(s) => {
            put_bool(out, true);
            put_u32(out, s.row0);
            put_u32(out, s.n_rows);
            put_u32(out, s.slot);
            put_u32(out, s.pos0 as u32);
            put_bool(out, s.direct);
        }
        Err(error) => {
            put_bool(out, false);
            put_str(out, &error.to_string());
        }
    }
}

fn push_step_record_section(out: &mut Vec<u8>) {
    // A plain record with two segments, plain-text positions and two output rows.
    let segments = [seg(0, 2, 5, 0, false), seg(2, 3, 1, 7, true)];
    let tokens = [10u32, 11, 12, 13, 14];
    let mut basic = StepRecord::new(&segments, &tokens, None, &[1, 4]).unwrap();
    push_record(out, &basic);
    basic.mark_replay(1).unwrap();
    basic.set_accepted(1, 2).unwrap();
    basic.set_position(0, -4).unwrap();
    basic.mark_commit(0).unwrap();
    push_record(out, &basic);
    put_bool(out, basic.tree(0));
    put_bool(out, basic.tree(1));
    push_segment_fields(out, &basic, 0);
    push_segment_fields(out, &basic, 1);
    put_u64(out, StepRecord::accepted_offset(0));
    put_u64(out, StepRecord::accepted_offset(1));

    // Explicit four-word positions and one output row.
    let positions = [[1, 2, 3, 4], [5, 6, 7, -8], [0, 0, 0, 0]];
    let with_positions =
        StepRecord::new(&[seg(0, 3, 2, -3, false)], &[1, 2, 3], Some(&positions), &[0]).unwrap();
    push_record(out, &with_positions);

    // A draft-tree record: the tree table, a commit path, a commit segment and a replay.
    let trees = [false, true];
    let tree_segments = [seg(0, 2, 0, 10, true), seg(2, 3, 1, 20, false)];
    let tree_tokens = [100u32, 101, 102, 103, 104];
    let tree_positions = [[10, 10, 10, 0], [11, 11, 11, 1], [20, 20, 20, 2], [21, 21, 21, 3], [22, 22, 22, 4]];
    let mut tree = StepRecord::new_with_trees(
        &tree_segments,
        &tree_tokens,
        Some(&tree_positions),
        &[0, 4],
        &trees,
    )
    .unwrap();
    tree.mark_tree(1).unwrap();
    tree.set_tree_arrays(&[-1, -1, 0, 0, 1], &[0, 1, 2, 3, 4]);
    tree.set_commit_path(1, &[0, 2, 3]).unwrap();
    tree.set_accepted(1, 2).unwrap();
    tree.set_position(1, -9).unwrap();
    tree.mark_commit(0).unwrap();
    tree.mark_replay(0).unwrap();
    push_record(out, &tree);
    for i in 0..5 {
        put_u32(out, tree.tree_parent(i) as u32);
        put_u32(out, tree.tree_step(i));
    }
    put_bool(out, tree.tree(0));
    put_bool(out, tree.tree(1));
    push_segment_fields(out, &tree, 0);
    push_segment_fields(out, &tree, 1);

    // A record with no rows at all.
    push_record(out, &StepRecord::new(&[], &[], None, &[]).unwrap());

    // Refusals, with their words.
    put_err(
        out,
        StepRecord::new(&[seg(0, 2, 0, 0, true)], &[1, 2], Some(&[[0; 4]; 3]), &[]),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 2, 0, 0, true), seg(1, 1, 1, 0, true)], &[1, 2], None, &[]),
    );
    put_err(out, StepRecord::new(&[seg(0, 2, 0, 0, true)], &[1, 2], None, &[2]));
    put_err(
        out,
        StepRecord::new_with_trees(&[seg(0, 1, 0, 0, true)], &[1], None, &[], &[true, false]),
    );
    put_err(out, StepRecord::new(&[seg(0, 1, 0, 0, false)], &[1], None, &[]).unwrap().mark_replay(0));
    put_err(
        out,
        StepRecord::new(&[seg(0, 1, 0, 0, true)], &[1], None, &[]).unwrap().mark_replay(9),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 2, 0, 0, true)], &[1, 2], None, &[]).unwrap().set_accepted(0, 5),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 2, 0, 0, true)], &[1, 2], None, &[]).unwrap().set_accepted(3, 1),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 1, 0, 0, true)], &[1], None, &[]).unwrap().mark_tree(0),
    );
    put_err(
        out,
        StepRecord::new_with_trees(&[seg(0, 1, 0, 0, true)], &[1], None, &[], &[true])
            .unwrap()
            .set_commit_path(3, &[0]),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 1, 0, 0, true)], &[1], None, &[]).unwrap().set_position(2, 0),
    );
    put_err(
        out,
        StepRecord::new(&[seg(0, 1, 0, 0, true)], &[1], None, &[]).unwrap().segment(4).map(|_| ()),
    );
}

fn step_code(step: SampleStep) -> Vec<u32> {
    match step {
        SampleStep::RawTop => vec![0],
        SampleStep::RawJoin => vec![1],
        SampleStep::Pass(mode, position) => vec![2, mode as u32, position],
        SampleStep::Stage(phase, position) => vec![3, phase as u32, position],
        SampleStep::Correct => vec![4],
        SampleStep::Top => vec![5],
        SampleStep::Join => vec![6],
        SampleStep::Level(descent, position, level) => {
            vec![7, descent as u32, position, level]
        }
        SampleStep::Decide(descent, position, level) => {
            vec![8, descent as u32, position, level]
        }
        SampleStep::Gather(position) => vec![9, position],
        SampleStep::Mirostat1(position) => vec![10, position],
        SampleStep::Pick => vec![11],
        SampleStep::Finish => vec![12],
        SampleStep::PostTop => vec![13],
        SampleStep::PostJoin => vec![14],
        SampleStep::PickLogit => vec![15],
        SampleStep::Report => vec![16],
    }
}

fn push_plan(out: &mut Vec<u8>, plan: SamplePlan, devices: u32) {
    put_bool(out, plan.logprobs());
    put_str(out, &format!("{plan:?}"));
    let steps = plan.steps(devices);
    put_u32(out, steps.len() as u32);
    for step in steps {
        for word in step_code(step) {
            put_u32(out, word);
        }
    }
}

fn sample_rows() -> Vec<SampleRow> {
    let mut rows = Vec::new();
    rows.push(SampleRow::NONE);

    let mut all = SampleParams::GREEDY;
    all.temperature = 0.73;
    all.top_k = 40;
    all.top_p = 0.92;
    all.min_p = 0.04;
    all.typical_p = 0.88;
    all.top_n_sigma = 1.3;
    all.xtc_probability = 0.5;
    all.xtc_threshold = 0.15;
    all.seed = 0x1234_5678_9abc_def0;
    all.logprobs = Logprobs { top: 5, chosen: true, after_chain: false };
    rows.push(all.row(3).with_entries(2, 4).with_mask(7));

    let mut dynamic = SampleParams::GREEDY;
    dynamic.temperature = 0.5;
    dynamic.dynatemp_range = 0.3;
    dynamic.dynatemp_exponent = 1.2;
    dynamic.top_k = 10;
    dynamic.logprobs = Logprobs { top: 0, chosen: true, after_chain: true };
    rows.push(dynamic.row(9));

    let mut mirostat1 = SampleParams::GREEDY;
    mirostat1.temperature = 0.9;
    mirostat1.mirostat = Some(Mirostat::V1);
    mirostat1.mirostat_mu = 4.5;
    mirostat1.vocab = 500;
    rows.push(mirostat1.row(12).with_entries(0, 1));

    let mut mirostat2 = SampleParams::GREEDY;
    mirostat2.mirostat = Some(Mirostat::V2);
    mirostat2.mirostat_mu = 2.0;
    mirostat2.vocab = 100_000;
    rows.push(mirostat2.row(15));

    let mut tail = SampleParams::GREEDY;
    tail.top_p = 0.8;
    tail.min_p = 0.02;
    tail.logprobs = Logprobs { top: 3, chosen: false, after_chain: false };
    rows.push(tail.row(20));

    let mut typical = SampleParams::GREEDY;
    typical.typical_p = 0.9;
    rows.push(typical.row(25));

    let mut raw = SampleParams::GREEDY;
    raw.logprobs = Logprobs { top: 20, chosen: true, after_chain: false };
    rows.push(raw.row(30));

    let mut post = SampleParams::GREEDY;
    post.logprobs = Logprobs { top: 1, chosen: false, after_chain: true };
    rows.push(post.row(35));

    let mut custom = SampleParams::GREEDY;
    custom.temperature = 1.0;
    custom.order = Order::new(&[Stage::TopP, Stage::TopK, Stage::MinP]).unwrap();
    rows.push(custom.row(40).for_draft().with_mask(11));

    rows
}

fn push_sample_section(out: &mut Vec<u8>) {
    let rows = sample_rows();
    for devices in [1u32, 2, 3] {
        push_plan(out, SamplePlan::of(&rows), devices);
    }
    push_plan(out, SamplePlan::of(&rows[..0]), 1);
    push_plan(out, SamplePlan::of(&rows[..0]), 2);

    let batch = SampleBatch {
        logits: DevicePtr::NULL.offset(0x1000),
        stride: 128,
        n_rows: 3,
        capacity: 8,
        n_local: 1000,
        tokens: DevicePtr::NULL.offset(0x2000),
        first: 5,
        inverse: DevicePtr::NULL.offset(0x3000),
        vocab: 4096,
        params: DevicePtr::NULL.offset(0x4000),
        entries: DevicePtr::NULL.offset(0x5000),
        masks: DevicePtr::NULL.offset(0x6000),
        mask_words: 128,
        out: DevicePtr::NULL.offset(0x7000),
        logprobs: DevicePtr::NULL.offset(0x8000),
        scratch: DevicePtr::NULL.offset(0x9000),
        exchange: DevicePtr::NULL.offset(0xa000),
        devices: 2,
        rank: 1,
    };
    put_ptr(out, batch.logits);
    put_u32(out, batch.stride);
    put_u32(out, batch.n_rows);
    put_u32(out, batch.capacity);
    put_u32(out, batch.n_local);
    put_ptr(out, batch.tokens);
    put_u32(out, batch.first);
    put_ptr(out, batch.inverse);
    put_u32(out, batch.vocab);
    put_ptr(out, batch.params);
    put_ptr(out, batch.entries);
    put_ptr(out, batch.masks);
    put_u32(out, batch.mask_words);
    put_ptr(out, batch.out);
    put_ptr(out, batch.logprobs);
    put_ptr(out, batch.scratch);
    put_ptr(out, batch.exchange);
    put_u32(out, batch.devices);
    put_u32(out, batch.rank);
    put_str(out, &format!("{batch:?}"));
}

fn push_dflash_section(out: &mut Vec<u8>) {
    put_u32(out, DFLASH_HEAD_DIM);
    put_u32(out, DFLASH_MAX_BLOCK);
    put_u32(out, DFLASH_MAX_TOP_K);
    put_u32(out, DFLASH_MAX_RANK);
    put_u64(out, DflashSeq::BYTES as u64);
    put_u64(out, DflashSelect::BYTES as u64);
    put_u64(out, DflashTreeNode::BYTES as u64);

    for (slot, position, from) in
        [(0u32, 0u32, 0u32), (1, 4096, 2048), (7, u32::MAX - 1, 123456), (0x8000_0000, 65535, 1)]
    {
        let seq = DflashSeq { slot, position, from };
        put_bytes(out, &seq.to_bytes());
    }

    for (newest, record_row, wanted, place) in
        [(0u32, u32::MAX, 0u32, 0u32), (151665, 42, 7, 3), (u32::MAX, 0, 16, 1000), (1, 2, 3, 4)]
    {
        let select = DflashSelect { newest, record_row, wanted, place };
        put_bytes(out, &select.to_bytes());
    }

    for (token, parent, depth, chance) in [
        (0u32, -2i32, 0u32, 0.0f32),
        (151665, -1, 1, 0.25),
        (17, 3, 4, 0.999999),
        (u32::MAX, i32::MIN, u32::MAX, -1.5),
    ] {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&token.to_le_bytes());
        bytes[4..8].copy_from_slice(&parent.to_le_bytes());
        bytes[8..12].copy_from_slice(&depth.to_le_bytes());
        bytes[12..16].copy_from_slice(&chance.to_bits().to_le_bytes());
        put_bytes(out, &bytes);
        let node = DflashTreeNode::from_bytes(&bytes);
        put_u32(out, node.token);
        put_u32(out, node.parent as u32);
        put_u32(out, node.depth);
        put_f32(out, node.chance);
    }

    for (layers, cells, kv) in
        [(1u32, 1u32, 128u32), (2, 8, 128), (5, 4096, 1024), (2, 2048, 1024), (16, 17, 130)]
    {
        put_u64(out, Ring::slot_bytes(layers, cells, kv));
    }

    let ring = Ring { ptr: DevicePtr::NULL.offset(0x1100), layers: 4, cells: 512, kv: 256 };
    put_ptr(out, ring.ptr);
    put_u32(out, ring.layers);
    put_u32(out, ring.cells);
    put_u32(out, ring.kv);

    let selector = Selector {
        successor: DevicePtr::NULL.offset(0x1200),
        predecessor: DevicePtr::NULL.offset(0x1300),
        ty: 12,
        row_bytes: 256,
        rank: 128,
        top_k: 8,
    };
    put_ptr(out, selector.successor);
    put_ptr(out, selector.predecessor);
    put_u32(out, selector.ty);
    put_u32(out, selector.row_bytes);
    put_u32(out, selector.rank);
    put_u32(out, selector.top_k);
}

fn push_attention_section(out: &mut Vec<u8>) {
    put_u32(out, ENTRY_CELLS);
    put_u32(out, FAR_ENTRY);
    put_u32(out, ATTN_STATUS_DIRECT_MEAN);
    put_u32(out, ATTN_STATUS_NONFINITE);
    put_u32(out, ATTN_STATUS_OVERFLOW);

    for format in CacheFormat::ALL {
        put_u32(out, format.id());
        put_u32(out, format.bits());
        put_u32(out, format.group_bytes());
        put_bool(out, format.has_mean());
        put_bool(out, format.is_rotated());
        put_u32(out, format.row_bytes(128));
        put_u32(out, format.row_bytes(256));
        put_u32(out, format.mean_bytes(128));
        put_u32(out, format.mean_bytes(256));
    }

    let rows = [
        AttnRow { table: 0, pos: 1, slot_base: 0, n_slots: 1 },
        AttnRow { table: 4, pos: 4096, slot_base: 9, n_slots: 3 },
        AttnRow { table: u32::MAX, pos: 0, slot_base: u32::MAX, n_slots: 0 },
    ];
    put_bytes(out, &AttnRow::to_bytes(&rows));
    for row in rows {
        put_u32(out, row.table);
        put_u32(out, row.pos);
        put_u32(out, row.slot_base);
        put_u32(out, row.n_slots);
    }

    let items = [
        AttnItem {
            table: 0,
            row0: 0,
            n_rows: 1,
            kv_head: 0,
            ranges_off: 0,
            n_ranges: 1,
            total: 128,
            flags: 1 | 2 | 4,
            slot: 0,
            swap_tile: 0,
            swap_entry: 0,
            window: 0,
        },
        AttnItem {
            table: 7,
            row0: 3,
            n_rows: 2,
            kv_head: 5,
            ranges_off: 11,
            n_ranges: 6,
            total: 9000,
            flags: 1 | 4 | 8 | 16,
            slot: 2,
            swap_tile: 13,
            swap_entry: 100,
            window: 512,
        },
        AttnItem::default(),
    ];
    put_bytes(out, &AttnItem::to_bytes(&items));
    for item in items {
        put_u32(out, item.table);
        put_u32(out, item.row0);
        put_u32(out, item.n_rows);
        put_u32(out, item.kv_head);
        put_u32(out, item.ranges_off);
        put_u32(out, item.n_ranges);
        put_u32(out, item.total);
        put_u32(out, item.flags);
        put_u32(out, item.slot);
        put_u32(out, item.swap_tile);
        put_u32(out, item.swap_entry);
        put_u32(out, item.window);
    }

    let layout = PlanLayout {
        items: 0,
        ranges: 48,
        rows: 96,
        row_ids: 144,
        written: 160,
        bytes: 256,
    };
    put_u64(out, layout.items);
    put_u64(out, layout.ranges);
    put_u64(out, layout.rows);
    put_u64(out, layout.row_ids);
    put_u64(out, layout.written);
    put_u64(out, layout.bytes);
}

fn push_misc_section(out: &mut Vec<u8>) {
    for format in [StateFormat::F32, StateFormat::F16] {
        put_u64(out, format.bytes());
        put_u32(out, if format == StateFormat::F32 { 0 } else { 1 });
    }
    for kind in [NormKind::Rms, NormKind::L2] {
        put_u32(out, if kind == NormKind::Rms { 0 } else { 1 });
    }

    let yarn = RopeYarn { factor: 4.0, low: 12, high: 40, keep: 0.25, magnitude: 1.5 };
    let rope = RopeParams {
        dim: 64,
        freq_base: 1_000_000.0,
        sections: [11, 22, 33, 44],
        normal: false,
        yarn: Some(yarn),
    };
    put_u32(out, rope.dim);
    put_f32(out, rope.freq_base);
    for section in rope.sections {
        put_u32(out, section);
    }
    put_bool(out, rope.normal);
    put_f32(out, yarn.factor);
    put_u32(out, yarn.low);
    put_u32(out, yarn.high);
    put_f32(out, yarn.keep);
    put_f32(out, yarn.magnitude);
    let plain = RopeParams { dim: 128, freq_base: 10_000.0, sections: [0; 4], normal: true, yarn: None };
    put_u32(out, plain.dim);
    put_f32(out, plain.freq_base);
    for section in plain.sections {
        put_u32(out, section);
    }
    put_bool(out, plain.normal);
    put_bool(out, plain.yarn.is_some());

    let shape = AttentionShape {
        n_head: 32,
        n_kv_head: 8,
        head_dim: 128,
        separate_gate: true,
        normal_rope: false,
    };
    put_u32(out, shape.n_head);
    put_u32(out, shape.n_kv_head);
    put_u32(out, shape.head_dim);
    put_bool(out, shape.separate_gate);
    put_bool(out, shape.normal_rope);

    let kept = KeptRows {
        rows: DevicePtr::NULL.offset(0x10),
        tokens: DevicePtr::NULL.offset(0x20),
        count: 7,
    };
    let embedding = EmbedRows {
        ty: GgmlType::Q8_0,
        n_vocab: 128,
        n_embd: 64,
        kept,
        staged: DevicePtr::NULL.offset(0x30),
    };
    put_u32(out, embedding.ty.id());
    put_u32(out, embedding.n_vocab);
    put_u32(out, embedding.n_embd);
    put_ptr(out, embedding.kept.rows);
    put_ptr(out, embedding.kept.tokens);
    put_u32(out, embedding.kept.count);
    put_ptr(out, embedding.staged);
    put_u64(out, embedding.row_bytes());
    let none = KeptRows::NONE;
    put_ptr(out, none.rows);
    put_ptr(out, none.tokens);
    put_u32(out, none.count);

    let read = StreamRead {
        read: DevicePtr::NULL.offset(0x40),
        norm: DevicePtr::NULL.offset(0x50),
        act: DevicePtr::NULL.offset(0x60),
    };
    put_ptr(out, read.read);
    put_ptr(out, read.norm);
    put_ptr(out, read.act);

    for set in [CommitSet::Deferred, CommitSet::Direct, CommitSet::All] {
        put_u32(out, set as u32);
    }
    for wire in [Wire::F16, Wire::F32] {
        put_u32(out, if wire == Wire::F16 { 0 } else { 1 });
        for (rows, d) in [(1u32, 64u32), (3, 128), (8, 8192)] {
            put_u64(out, partial_wire_bytes(wire, rows, d));
        }
    }

    for shape in [
        HeadShape { n_head: 8, head_dim: 72, n_patches: 12 },
        HeadShape { n_head: 16, head_dim: 96, n_patches: 2001 },
        HeadShape { n_head: 4, head_dim: 128, n_patches: 7 },
    ] {
        put_u32(out, shape.n_head);
        put_u32(out, shape.head_dim);
        put_u32(out, shape.n_patches);
        put_u32(out, shape.pitch());
        put_u64(out, shape.bytes());
        put_u32(out, shape.width());
    }

    let grid = PositionGrid { n: 1536, side: 24, pw: 47, ph: 31, sfx: 2.0, sfy: 1.25 };
    put_u32(out, grid.n);
    put_u32(out, grid.side);
    put_u32(out, grid.pw);
    put_u32(out, grid.ph);
    put_f32(out, grid.sfx);
    put_f32(out, grid.sfy);
}

fn golden_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    push_step_record_section(&mut out);
    push_sample_section(&mut out);
    push_dflash_section(&mut out);
    push_attention_section(&mut out);
    push_misc_section(&mut out);
    out
}

#[test]
fn the_golden_bytes_of_the_plain_data_do_not_change() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../core/tests/golden/stepdata.bin");
    let golden = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("reads {}: {error}", path.display()));
    let bytes = golden_bytes();
    assert_eq!(bytes.len(), golden.len(), "length");
    if bytes != golden {
        let at = bytes
            .iter()
            .zip(&golden)
            .position(|(a, b)| a != b)
            .unwrap_or(bytes.len().min(golden.len()));
        panic!("the golden bytes changed at byte {at}");
    }
}
