//! The MTP block of `qwen4exp` in the CPU reference, on a small made-up
//! model and a made-up block for it: no model file is needed.
//!
//! What is tested is the block against itself (a row has the same bits alone,
//! in a window and after a commit; a chain is its links one by one and leaves
//! no trace) and its input against a naive transcription of section 4 of
//! `docs/dev/studies/qwen4exp-architecture.md`. What the block of the real model
//! guesses is measured in `qwen4exp_real.rs`.

use std::path::PathBuf;

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_model::files::FileError;
use ares_model::qwen4exp::synthetic::{Synthetic, Types};
use ares_model::qwen4exp::{
    Config, Error, LogitRows, MtpState, MtpWeights, Reference, SequenceState, Weights,
};

fn open(name: &str, bytes: &[u8]) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("q4-draft-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The trunk's residual after its last layer for `tokens`, `D` values a row.
fn trunk_out(reference: &Reference<'_, '_>, config: &Config, tokens: &[u32]) -> Vec<f32> {
    let state = SequenceState::new(config);
    reference.window(&state, tokens, LogitRows::None).expect("the trunk").trunk_out
}

#[test]
fn the_made_up_block_loads_as_described() {
    let model = Synthetic::small(11).types(Types::Shipped);
    let gguf = open("loads-model", &model.bytes());
    let file = open("loads", &model.draft_bytes(Some((GgmlType::Q8_0, GgmlType::F16))));
    let config = Config::from_gguf(&gguf).expect("config");
    let head = MtpWeights::load(&file, &config).expect("the block");
    let s = &model.shape;

    // Gate and up are the two halves of an expert's slab of the fused tensor.
    let fused = file.data(file.tensor("mtp.layers.0.mlp.experts.gate_up_proj").expect("tensor"));
    let per = fused.len() / s.n_expert;
    let moe = head.layer.moe();
    assert_eq!((moe.gate.ty(), moe.down.ty()), (GgmlType::Q8_0, GgmlType::F16));
    assert_eq!(moe.gate.expert_bytes(), per / 2);
    assert_eq!(moe.gate.expert(5).bytes(), &fused[5 * per..5 * per + per / 2]);
    assert_eq!(moe.up.expert(5).bytes(), &fused[5 * per + per / 2..6 * per]);
    assert_eq!((moe.up.span(), moe.down.span().0), ((per / 2, per), 0));
    assert_eq!((moe.up.expert(0).rows(), moe.up.expert(0).cols()), (s.expert_ff, s.n_embd));

    // The indexer's projections are the rows of one tensor: queries, then the key.
    let ares_model::qwen4exp::weights::Mixer::Attention(a) = &head.layer.mixer else {
        panic!("the block is an attention layer");
    };
    assert_eq!(a.indexer_q.rows(), s.indexer_heads * s.indexer_dim);
    assert_eq!(a.indexer_k.rows(), s.indexer_dim);
    let both =
        file.data(file.tensor("mtp.layers.0.self_attn.indexer.index_qk_proj.weight").expect("t"));
    let row = both.len() / ((s.indexer_heads + 1) * s.indexer_dim);
    assert_eq!(a.indexer_k.bytes(), &both[s.indexer_heads * s.indexer_dim * row..]);

    // The file's norm weights are `w`; the table holds `1 + w`.
    let raw = file.data(file.tensor("mtp.pre_fc_norm_embedding.weight").expect("tensor"));
    let w0 = f32::from_le_bytes(raw[..4].try_into().expect("four bytes"));
    assert_eq!(head.norm_embedding[0], 1.0 + w0);
    assert!(head.output_mixer.inject.is_none() && head.layer.attn_mixer.inject.is_some());
    assert_eq!(head.norm_hidden.len(), config.wide());
}

#[test]
fn a_model_file_gives_its_block_only_when_it_carries_one_and_a_block_of_another_shape_is_refused() {
    let model = Synthetic::small(12);
    let gguf = open("refused-model", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    // A model file gives its MTP block (`--drafters mtp`) when it carries
    // one; one that carries none is refused by the first tensor it lacks.
    let error = MtpWeights::load(&gguf, &config).expect_err("a model without its block");
    assert!(
        matches!(&error, Error::File(FileError::MissingTensor { name }) if name.starts_with("mtp.")),
        "{error}"
    );
    let experts = (GgmlType::F32, GgmlType::F32);
    let carries = open("model-with-block", &model.bytes_with_mtp(experts));
    let in_model = MtpWeights::load(&carries, &config).expect("the block of the model file");
    let own = open("own-block", &model.draft_bytes(Some(experts)));
    let alone = MtpWeights::load(&own, &config).expect("the block of a file of its own");
    assert_eq!(
        in_model.fc_embedding.matrix.bytes(),
        alone.fc_embedding.matrix.bytes(),
        "the same block"
    );
    assert_eq!(in_model.norm_hidden, alone.norm_hidden);

    let mut other = model.clone();
    other.shape.expert_ff *= 2;
    let file = open("refused-shape", &other.draft_bytes(None));
    let error = MtpWeights::load(&file, &config).expect_err("another shape");
    assert!(matches!(error, Error::File(FileError::TensorShape { .. })), "{error}");
}

#[test]
fn a_model_file_that_carries_its_block_as_the_layer_after_its_own_gives_that_block() {
    // Unsloth's files of Qwen4-35B-A3B: the block under the fork's names as layer `n_layer`
    // of the model file, its stream mixers' down and inject merged as the model's are.
    let model = Synthetic::small(14).types(Types::Shipped);
    let experts = Some((GgmlType::Q8_0, GgmlType::F16));
    let gguf = open("carried-model", &model.bytes_merged(experts, true));
    let config = Config::from_gguf(&gguf).expect("config");
    assert!(MtpWeights::in_model_file(&gguf) && !MtpWeights::is_block_file(&gguf));
    let carried = MtpWeights::load(&gguf, &config).expect("the block of the model file");
    let own = open("carried-own", &model.draft_bytes_named(experts, false));
    assert!(MtpWeights::is_block_file(&own) && !MtpWeights::in_model_file(&own));
    let alone = MtpWeights::load(&own, &config).expect("the block of a file of its own");
    assert_eq!(carried.fc_hidden.matrix.bytes(), alone.fc_hidden.matrix.bytes());
    assert_eq!(
        carried.layer.moe().down.expert(3).bytes(),
        alone.layer.moe().down.expert(3).bytes()
    );
    let (a, b) = (&carried.layer.ffn_mixer, &alone.layer.ffn_mixer);
    assert_eq!(a.down.bytes(), b.down.bytes());
    assert_eq!(a.inject.map(|m| m.bytes()), b.inject.map(|m| m.bytes()));
    assert_eq!(
        carried.expert_places(&gguf).map(|p| p[2].len),
        alone.expert_places(&own).map(|p| p[2].len)
    );
    // Only the block's tensors are the block's.
    assert_eq!(
        MtpWeights::file_bytes(&gguf),
        MtpWeights::file_bytes(&own),
        "the model's tensors are not the block's"
    );

    // The model's own weights leave the block's layer to the block.
    let weights = Weights::load(&gguf, &config).expect("the model");
    assert_eq!(weights.layers.len(), config.n_layer);
}

#[test]
fn the_input_is_the_projected_streams_plus_the_projected_embedding() {
    let model = Synthetic::small(13);
    let gguf = open("input-model", &model.bytes());
    let file = open("input", &model.draft_bytes(None));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&file, &config).expect("the block");
    let reference = Reference::new(&config, &weights).threads(2);
    let tokens = model.shape.tokens(4, 3);
    let rt = trunk_out(&reference, &config, &tokens[..3]);
    let input = reference.mtp_input(&head, &rt, &tokens[1..]);

    // The same in plain f64 sums, one value at a time.
    let (n, wide) = (config.n_embd, config.wide());
    let rms = |x: &[f32]| {
        (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64
            + f64::from(config.rms_eps))
        .sqrt()
    };
    let product = |w: &ares_model::qwen4exp::weights::Projection<'_>, x: &[f64]| -> Vec<f64> {
        let mut row = vec![0.0f32; w.cols()];
        (0..w.rows())
            .map(|r| {
                w.decode_row(r, &mut row);
                row.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum()
            })
            .collect()
    };
    let mut worst = 0.0f64;
    for t in 0..3 {
        let mut emb = vec![0.0f32; n];
        weights.token_embd.decode_row(tokens[t + 1] as usize, &mut emb);
        let scale = rms(&emb);
        let en: Vec<f64> = emb
            .iter()
            .zip(&head.norm_embedding)
            .map(|(x, w)| f64::from(*x) / scale * f64::from(*w))
            .collect();
        let e = product(&head.fc_embedding, &en);
        let row = &rt[t * wide..(t + 1) * wide];
        for c in 0..config.n_stream {
            // Every stream is normed by itself.
            let scale = rms(&row[c * n..(c + 1) * n]);
            let hn: Vec<f64> = (0..n)
                .map(|i| f64::from(row[c * n + i]) / scale * f64::from(head.norm_hidden[c * n + i]))
                .collect();
            let h = product(&head.fc_hidden, &hn);
            for i in 0..n {
                let got = f64::from(input[t * wide + c * n + i]);
                worst = worst.max((got - (h[i] + e[i])).abs());
            }
        }
    }
    assert!(worst < 2e-5, "the input is {worst} from the transcription");
}

#[test]
fn a_row_has_the_same_bits_alone_in_a_window_and_after_a_commit() {
    let model = Synthetic::small(14).types(Types::Shipped);
    let gguf = open("rows-model", &model.bytes());
    let file = open("rows", &model.draft_bytes(None));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&file, &config).expect("the block");
    let reference = Reference::new(&config, &weights).threads(2);
    // Past the dense limit of the made-up model (11 cells), so the block's
    // own indexer selects.
    let n = 19;
    let tokens = model.shape.tokens(n + 1, 5);
    let rt = trunk_out(&reference, &config, &tokens[..n]);
    let wide = config.wide();

    let whole = reference
        .draft_window(&head, &MtpState::new(), &rt, &tokens[1..], LogitRows::All)
        .expect("one window");
    assert_eq!(whole.rows(), n);
    assert!(whole.logits.iter().all(|v| v.is_finite()));

    // Row by row, each committed; and in two windows with a rejected tail.
    let mut state = MtpState::new();
    for t in 0..n {
        let row = reference
            .draft_window(
                &head,
                &state,
                &rt[t * wide..(t + 1) * wide],
                &tokens[t + 1..t + 2],
                LogitRows::All,
            )
            .expect("a row");
        assert_eq!(bits(&row.out), bits(&whole.out[t * wide..(t + 1) * wide]), "row {t}");
        assert_eq!(bits(row.logits_of(0).unwrap()), bits(whole.logits_of(t).unwrap()));
        assert_eq!(row.draft(0), whole.draft(t));
        reference.mtp_commit(&mut state, &row, 1).expect("commit");
    }
    let mut split = MtpState::new();
    let first = reference
        .draft_window(&head, &split, &rt[..9 * wide], &tokens[1..10], LogitRows::None)
        .expect("nine rows");
    // Six of the nine count; the other three leave no trace.
    reference.mtp_commit(&mut split, &first, 6).expect("commit");
    assert_eq!(split.position(), 6);
    let rest = reference
        .draft_window(&head, &split, &rt[6 * wide..], &tokens[7..], LogitRows::All)
        .expect("the rest");
    assert_eq!(bits(&rest.out), bits(&whole.out[6 * wide..]));
    reference.mtp_commit(&mut split, &rest, n - 6).expect("commit");
    assert_eq!(split, state);
    assert_eq!(state.kv().0.len(), n * config.attention_dims().1);

    assert!(matches!(
        reference.mtp_commit(&mut split, &rest, 1),
        Err(Error::WindowPosition { .. })
    ));
}

#[test]
fn a_chain_is_its_links_one_by_one_and_leaves_the_state() {
    let model = Synthetic::small(15);
    let gguf = open("chain-model", &model.bytes());
    let file = open("chain", &model.draft_bytes(None));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let head = MtpWeights::load(&file, &config).expect("the block");
    let reference = Reference::new(&config, &weights).threads(2);
    let n = 6;
    let tokens = model.shape.tokens(n + 1, 8);
    let rt = trunk_out(&reference, &config, &tokens[..n]);
    let wide = config.wide();

    // The block has followed the first five cells; the chain starts at the sixth.
    let mut state = MtpState::new();
    let followed = reference
        .draft_window(&head, &state, &rt[..5 * wide], &tokens[1..6], LogitRows::None)
        .expect("follow");
    reference.mtp_commit(&mut state, &followed, 5).expect("commit");
    let before = state.clone();
    let drafts =
        reference.draft_chain(&head, &state, &rt[5 * wide..], tokens[6], 3).expect("a chain");
    assert_eq!(state, before, "a chain is provisional");
    assert_eq!(drafts.len(), 3);

    // By hand: each link starts from the residual of the one before and is
    // paired with its draft.
    let (mut r, mut token) = (rt[5 * wide..].to_vec(), tokens[6]);
    for (j, draft) in drafts.iter().enumerate() {
        let link =
            reference.draft_window(&head, &state, &r, &[token], LogitRows::All).expect("link");
        assert_eq!(link.start, 5 + j);
        assert_eq!(link.draft(0), Some(*draft), "link {j}");
        reference.mtp_commit(&mut state, &link, 1).expect("commit");
        (r, token) = (link.out, *draft);
    }
}

/// The block of `model` from its packed file and from a file of the fork's
/// names (with the copies of the embedding and head of the self-contained
/// variants when `copies`).
fn both_forms(model: &Synthetic, name: &str, copies: bool) -> (Gguf, Gguf) {
    let experts = Some((GgmlType::Q8_0, GgmlType::F16));
    let packed = open(&format!("{name}-packed"), &model.draft_bytes(experts));
    let named = open(&format!("{name}-named"), &model.draft_bytes_named(experts, copies));
    (packed, named)
}

#[test]
fn a_block_under_the_forks_names_is_the_packed_block() {
    let model = Synthetic::small(16).types(Types::Shipped);
    let gguf = open("named-model", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    for copies in [false, true] {
        let (packed, named) = both_forms(&model, &format!("same-{copies}"), copies);
        assert!(MtpWeights::is_block_file(&packed) && MtpWeights::is_block_file(&named));
        let a = MtpWeights::load(&packed, &config).expect("the packed block");
        let b = MtpWeights::load(&named, &config).expect("the block under the fork's names");

        // The norm weights hold `1 + w` in both, to the bit.
        assert_eq!(bits(&a.norm_embedding), bits(&b.norm_embedding));
        assert_eq!(bits(&a.norm_hidden), bits(&b.norm_hidden));
        assert_eq!(bits(&a.output_mixer.norm), bits(&b.output_mixer.norm));
        assert_eq!(bits(&a.layer.attn_mixer.norm), bits(&b.layer.attn_mixer.norm));

        // The two projections are the halves of one matrix's columns.
        assert_eq!(b.fc_embedding.columns, 0..config.n_embd);
        assert_eq!(b.fc_hidden.columns, config.n_embd..2 * config.n_embd);
        for p in [(&a.fc_embedding, &b.fc_embedding), (&a.fc_hidden, &b.fc_hidden)] {
            let (mut x, mut y) = (vec![0.0; config.n_embd], vec![0.0; config.n_embd]);
            for row in [0, 7, config.n_embd - 1] {
                p.0.decode_row(row, &mut x);
                p.1.decode_row(row, &mut y);
                assert_eq!(bits(&x), bits(&y), "row {row}");
            }
        }

        // Gate, up and down of an expert are the same bytes, each from a
        // tensor of its own.
        let (ma, mb) = (a.layer.moe(), b.layer.moe());
        for e in [0, 5, model.shape.n_expert - 1] {
            assert_eq!(ma.gate.expert(e).bytes(), mb.gate.expert(e).bytes());
            assert_eq!(ma.up.expert(e).bytes(), mb.up.expert(e).bytes());
            assert_eq!(ma.down.expert(e).bytes(), mb.down.expert(e).bytes());
        }
        let places = b.expert_places(&named).expect("the experts are in the file");
        let gate = named.tensor(&format!("blk.{}.ffn_gate_exps.weight", config.n_layer));
        assert_eq!(places[0].base, gate.expect("gate").offset);
        assert_eq!(places[1].stride, mb.up.expert_bytes());

        // The copies of the embedding and head are not the block's.
        let block = MtpWeights::file_bytes(&named);
        let all: u64 = named.tensors().iter().map(|t| t.size).sum();
        let copied = if copies { 2 * (config.n_embd * config.n_vocab * 4) as u64 } else { 0 };
        assert_eq!(block + copied, all);
    }
}

#[test]
fn the_block_under_the_forks_names_drafts_what_the_packed_block_drafts() {
    let model = Synthetic::small(17).types(Types::Shipped);
    let gguf = open("named-drafts-model", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let reference = Reference::new(&config, &weights).threads(2);
    let (packed, named) = both_forms(&model, "drafts", true);
    let a = MtpWeights::load(&packed, &config).expect("the packed block");
    let b = MtpWeights::load(&named, &config).expect("the block under the fork's names");
    let n = 9;
    let tokens = model.shape.tokens(n + 1, 6);
    let rt = trunk_out(&reference, &config, &tokens[..n]);
    assert_eq!(
        bits(&reference.mtp_input(&a, &rt, &tokens[1..])),
        bits(&reference.mtp_input(&b, &rt, &tokens[1..]))
    );
    let window = |head| {
        reference
            .draft_window(head, &MtpState::new(), &rt, &tokens[1..], LogitRows::All)
            .expect("a window")
    };
    let (wa, wb) = (window(&a), window(&b));
    assert_eq!(bits(&wa.out), bits(&wb.out));
    assert_eq!(bits(&wa.logits), bits(&wb.logits));
}

#[test]
fn a_file_of_the_forks_names_is_a_block_only_as_the_layer_after_the_models() {
    let model = Synthetic::small(18);
    let gguf = open("named-refused-model", &model.bytes());
    let config = Config::from_gguf(&gguf).expect("config");
    // The model file itself is no file of a block.
    assert!(!MtpWeights::is_block_file(&gguf));
    // A block made for a model of another depth is refused by what it is.
    let mut deeper = model.clone();
    deeper.shape.n_layer += 4;
    let file = open("named-deeper", &deeper.draft_bytes_named(None, false));
    assert!(MtpWeights::is_block_file(&file));
    let error = MtpWeights::load(&file, &config).expect_err("another depth");
    assert!(matches!(&error, Error::Inconsistent { what } if what.contains("layer")), "{error}");
}

/// A split by layers counts the drafters' bytes on the device that takes the head (the MTP
/// block's experts stay resident there), and the inbox of the residual on every device after
/// the first: what is left there is the room for slots, so the split balances the share of
/// each device's experts in VRAM as the store will lay it out, and the head's device gives up
/// layers to the drafters.
#[test]
fn a_split_by_layers_counts_the_drafters_on_the_device_with_the_head() {
    use ares_model::qwen4exp::device::{DeviceMemory, Options, Placement};
    use ares_model::qwen4exp::synthetic::Shape;
    // A shape whose experts the device's kernels take (as the runtime's tests make it).
    let shape = Shape {
        n_embd: 256,
        mixer_rank: 32,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        rope_dim: 64,
        rope_sections: [11, 11, 10, 0],
        indexer_heads: 3,
        indexer_dim: 128,
        state_size: 128,
        n_k_heads: 2,
        n_v_heads: 4,
        n_expert: 48,
        n_expert_used: 3,
        // Experts that weigh more than a layer's dense weights, as Flash-Next's do: a layer
        // that moves changes the shares of the experts in VRAM more than its dense weights.
        expert_ff: 1024,
        shared_ff: 64,
        ngram: None,
        ..Shape::small()
    };
    let model = Synthetic { shape, ..Synthetic::small(19) }.types(Types::Shipped);
    let gguf = open("split-model", &model.bytes_with_experts(GgmlType::IQ2_S, GgmlType::Q2_0));
    let config = Config::from_gguf(&gguf).expect("config");
    let weights = Weights::load(&gguf, &config).expect("weights");
    let n = config.n_layer;
    let memory = |budget: u64| DeviceMemory { budget, multiprocessors: 46 };
    let (plain, drafters) = (Options::default(), 4096u64);
    let with = Options { drafter_bytes: drafters, ..Options::default() };
    // The least budget on which all layers and the head fit one device, by halving.
    let fits =
        |budget: u64| Placement::at(&config, &weights, &plain, &[memory(budget)], &[0, n]).is_ok();
    let (mut lo, mut hi) = (0u64, 16u64 << 30);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) { hi = mid } else { lo = mid }
    }
    // A budget with a few slots' room beside that: less than the experts take.
    let alone =
        Placement::at(&config, &weights, &plain, &[memory(hi + (1 << 20))], &[0, n]).unwrap();
    let room = alone.devices[0].slots.min(alone.devices[0].experts / 2);
    let budget = hi + room;
    let one = |opts: &Options| {
        Placement::at(&config, &weights, opts, &[memory(budget)], &[0, n]).unwrap().devices[0].slots
    };
    assert_eq!(one(&plain), room);
    assert_eq!(one(&with), room - drafters, "the head's device has the drafters' bytes less room");
    // Two devices on which each holds about half of its layers' experts in slots, with
    // drafters of an eighth of all experts' bytes: without them the layers part evenly; with
    // them the head's device gives up layers, and the shares of the experts in VRAM stay closer
    // than with the even split and the drafters on the head's device.
    let all_experts = alone.devices[0].experts;
    // The least budget on which two devices hold half of their layers' experts each.
    let worst = |opts: &Options, budget: u64| {
        Placement::plan(&config, &weights, opts, &[memory(budget); 2])
            .map_or(0.0, |p| p.devices.iter().map(|d| d.slot_share()).fold(f64::INFINITY, f64::min))
    };
    let (mut lo, mut hi) = (0u64, budget);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if worst(&plain, mid) >= 0.5 { hi = mid } else { lo = mid }
    }
    let budget = hi;
    let with = Options { drafter_bytes: all_experts / 8, ..Options::default() };
    let two =
        |opts: &Options| Placement::plan(&config, &weights, opts, &[memory(budget); 2]).unwrap();
    let (a, b) = (two(&plain), two(&with));
    assert!(a.devices[1].head && b.devices[1].head, "the last device takes the head");
    assert!(
        b.devices[1].layers.len() < a.devices[1].layers.len(),
        "the head's device gives up layers: {:?} against {:?}",
        b.devices,
        a.devices
    );
    // A device after the first receives the residual of a step's rows in two parcels, which
    // the runtime takes there before the model opens: what it has for slots is that less.
    let (rows, k) = (4096u32, n / 2);
    let at = |opts: &Options| {
        Placement::at(&config, &weights, opts, &[memory(1 << 30); 2], &[0, k, n]).unwrap()
    };
    let (narrow, wide) = (at(&plain), at(&Options { max_rows: rows, ..Options::default() }));
    let inbox = 2 * u64::from(rows - plain.max_rows) * (config.n_stream * config.n_embd) as u64 * 4;
    let grew = |d: usize| wide.devices[d].step - narrow.devices[d].step;
    // The scratch of both parts grows alike with the rows (no head's logits per row here).
    assert!(grew(1) >= grew(0) + inbox, "{} against {} and the inbox's {inbox}", grew(1), grew(0));
    let gap = |p: &Placement| (p.devices[0].slot_share() - p.devices[1].slot_share()).abs();
    let kept = Placement::at(
        &config,
        &weights,
        &with,
        &[memory(budget); 2],
        &[0, a.devices[0].layers.end, n],
    )
    .expect("the split without the drafters");
    assert!(
        gap(&b) < gap(&kept),
        "shares {:.3} | {:.3} against {:.3} | {:.3} where the layers stay",
        b.devices[0].slot_share(),
        b.devices[1].slot_share(),
        kept.devices[0].slot_share(),
        kept.devices[1].slot_share()
    );
}
