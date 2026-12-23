//! The minimal `deepseek41` runtime on one CUDA device, on a made-up model
//! with the geometry its kernels require, held to the CPU reference.
//!
//! The synthetic model has four layers: one sliding-window-only layer, one
//! ratio-2 source layer, one ratio-1 source layer and one ratio-1 layer that
//! reads the compressed cells of the layer before it. It has no Engram block
//! (its table is IQ4_NL in a real file) and all weights are f32.
//!
//! The runtime runs the indexer's top-k selection over the compressed cells
//! and turns the selected cells into attention ranges; the synthetic sequence
//! stays short so every compressed cell fits the top-k without a candidate
//! mask cut. The routed experts are planned in the expert store's tiers (all
//! in VRAM for this tiny model). Residuals are internal scratch of the part
//! and are not exposed by `DeviceModel`; the test compares the logits of every
//! prefill row and of the decode rows and the greedy tokens they pick.
//!
//! The GPU test opens a card, so it runs only with `ARES_TEST_CUDA=1`:
//!
//! ```sh
//! ARES_TEST_CUDA=1 cargo test -p ares-model --test deepseek41_gpu -- --test-threads=1
//! ```

#![allow(clippy::undocumented_unsafe_blocks)]

mod common;

use std::path::Path;

use ares_core::Ledger;
use ares_cuda::{Device, DeviceBuffer, DevicePtr, Kernels, PinnedBuffer, Stream};
use ares_gguf::{Gguf, GgufBuilder};
use ares_gpu::ENTRY_CELLS;
use ares_model::deepseek41::runtime::{DeepSeek41, DeepSeek41Options, OpenError, page_bytes};
use ares_model::deepseek41::runtime::{PREFILL_CHUNK_ROWS, PREFILL_MAX_ROWS};
use ares_model::deepseek41::{Config, LogitRows, Reference, SequenceState, Weights};
use ares_runtime::{
    DeviceContext, DeviceModel, Links, Model, PinnedRam, RecordView, RecordWriter, Row,
    StepContext, TableUpdate,
};
use ares_tokenizer::Tokenizer;
use common::helpers::{argmax, floats, is_near_best, rel_l2};

/// The geometry of a synthetic model. Dims of the GPU model are the smallest
/// the DeepSeek-V4.1 kernels accept, except the expert inner width (64).
struct Spec {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    q_lora: usize,
    o_groups: usize,
    o_lora: usize,
    n_expert: usize,
    used: usize,
    ff: usize,
    hc: usize,
    n_vocab: usize,
    ix_heads: usize,
    ix_key: usize,
    sliding_window: usize,
    top_k: usize,
    ratios: Vec<u32>,
    kv_sources: Vec<u32>,
    ix_sources: Vec<u32>,
    cand_source: u32,
}

impl Spec {
    fn full() -> Self {
        Self {
            n_layer: 4,
            n_embd: 64,
            n_head: 64,
            head_dim: 512,
            rope_dim: 64,
            q_lora: 32,
            o_groups: 8,
            o_lora: 32,
            n_expert: 4,
            used: 2,
            ff: 64,
            hc: 4,
            n_vocab: 256,
            ix_heads: 32,
            ix_key: 128,
            sliding_window: 64,
            top_k: 16,
            ratios: vec![0, 2, 1, 1],
            kv_sources: vec![1, 2],
            ix_sources: vec![1, 2],
            cand_source: 2,
        }
    }

    fn tiny() -> Self {
        Self {
            n_layer: 4,
            n_embd: 64,
            n_head: 4,
            head_dim: 32,
            rope_dim: 4,
            q_lora: 4,
            o_groups: 2,
            o_lora: 4,
            n_expert: 4,
            used: 2,
            ff: 8,
            hc: 4,
            n_vocab: 256,
            ix_heads: 2,
            ix_key: 32,
            sliding_window: 32,
            top_k: 3,
            ratios: vec![0, 0, 2, 1],
            kv_sources: vec![2, 3],
            ix_sources: vec![2, 3],
            cand_source: 3,
        }
    }
}

/// Independent pseudorandom values in [-0.06, 0.06] from SplitMix64. A plain
/// 64-bit LCG on `i` and `seed` gives successive samples of one arithmetic
/// progression; in the wide matrices (`attn_output_a` is 256 by 4096) that
/// leaves them strongly correlated and low rank, so the reference's fp8/fp4
/// discontinuities amplify a tiny cache or arithmetic rounding past 0.1.
fn values(count: usize, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let top = ((z >> 32) as u32) % 2001;
            (top as f32 - 1000.0) / 1000.0 * 0.06
        })
        .collect()
}

fn matrix(b: GgufBuilder, name: &str, cols: usize, rows: usize, seed: u64) -> GgufBuilder {
    b.tensor_f32(name, &[cols as u64, rows as u64], &values(cols * rows, seed))
}

fn vector(b: GgufBuilder, name: &str, len: usize, value: f32) -> GgufBuilder {
    b.tensor_f32(name, &[len as u64], &vec![value; len])
}

fn vector_values(b: GgufBuilder, name: &str, vals: &[f32]) -> GgufBuilder {
    b.tensor_f32(name, &[vals.len() as u64], vals)
}

fn byte_tokens() -> Vec<String> {
    (0..=255u8)
        .map(|byte| {
            let printable = matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
            let moved =
                (0..byte).filter(|b| !matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)).count();
            let at = if printable { u32::from(byte) } else { 0x100 + moved as u32 };
            char::from_u32(at).unwrap().to_string()
        })
        .collect()
}

fn builder(spec: &Spec) -> GgufBuilder {
    let n = spec.n_embd;
    let q_dim = spec.n_head * spec.head_dim;
    let group_cols = q_dim / spec.o_groups;
    let n_mix = spec.hc * (2 + spec.hc);
    let wide = spec.hc * n;
    let o_width = spec.o_groups * spec.o_lora;

    let mut b = GgufBuilder::new()
        .str("general.architecture", "deepseek41")
        .u32("deepseek41.block_count", spec.n_layer as u32)
        .u32("deepseek41.context_length", 128)
        .u32("deepseek41.embedding_length", n as u32)
        .u32("deepseek41.attention.head_count", spec.n_head as u32)
        .u32("deepseek41.attention.head_count_kv", 1)
        .str("deepseek41.rope.scaling.type", "yarn")
        .f32("deepseek41.rope.scaling.factor", 16.0)
        .u32("deepseek41.rope.scaling.original_context_length", 64)
        .f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0)
        .f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0)
        .f32("deepseek41.rope.freq_base", 10_000.0)
        .f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("deepseek41.expert_count", spec.n_expert as u32)
        .u32("deepseek41.expert_used_count", spec.used as u32)
        .u32("deepseek41.expert_gating_func", 4)
        .u32("deepseek41.attention.key_length", spec.head_dim as u32)
        .u32("deepseek41.attention.value_length", spec.head_dim as u32)
        .u32("deepseek41.rope.dimension_count", spec.rope_dim as u32)
        .u32("deepseek41.attention.q_lora_rank", spec.q_lora as u32)
        .u32("deepseek41.attention.sliding_window", spec.sliding_window as u32)
        .u32("deepseek41.expert_feed_forward_length", spec.ff as u32)
        .u32("deepseek41.expert_shared_count", 1)
        .f32("deepseek41.expert_weights_scale", 1.5)
        .bool("deepseek41.expert_weights_norm", true)
        .f32_array("deepseek41.swiglu_clamp_exp", &vec![10.0; spec.n_layer])
        .f32_array("deepseek41.swiglu_clamp_shexp", &vec![10.0; spec.n_layer])
        .u32("deepseek41.attention.indexer.head_count", spec.ix_heads as u32)
        .u32("deepseek41.attention.indexer.key_length", spec.ix_key as u32)
        .u32("deepseek41.attention.indexer.top_k", spec.top_k as u32)
        .u32("deepseek41.attention.output_group_count", spec.o_groups as u32)
        .u32("deepseek41.attention.output_lora_rank", spec.o_lora as u32)
        .u32_array("deepseek41.attention.compress_ratios", &spec.ratios)
        .f32("deepseek41.attention.compress_rope_freq_base", 160_000.0)
        .u32("deepseek41.hyper_connection.count", spec.hc as u32)
        .u32("deepseek41.hyper_connection.sinkhorn_iterations", 4)
        .f32("deepseek41.hyper_connection.epsilon", 1e-6)
        .u32("deepseek41.embedding_length_out", wide as u32)
        .u32_array("deepseek41.attention.kv_source_layers", &spec.kv_sources)
        .u32_array("deepseek41.attention.indexer.source_layers", &spec.ix_sources)
        .u32("deepseek41.attention.indexer.candidate_source_layer", spec.cand_source)
        .u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2)
        .u32("deepseek41.attention.indexer.candidate_block_size", 8)
        .u32("deepseek41.hash_layer_count", 0);

    b = b
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .str_array("tokenizer.ggml.tokens", &byte_tokens())
        .i32_array("tokenizer.ggml.token_type", &vec![1; spec.n_vocab])
        .str_array::<&str>("tokenizer.ggml.merges", &[]);

    b = matrix(b, "token_embd.weight", n, spec.n_vocab, 1);
    b = vector(b, "output_norm.weight", n, 1.0);
    b = matrix(b, "output.weight", n, spec.n_vocab, 2);

    for layer in 0..spec.n_layer {
        let p = format!("blk.{layer}");
        let seed = 100 * (layer as u64 + 1);
        let ratio = spec.ratios[layer];
        let is_source = spec.kv_sources.contains(&(layer as u32));
        let is_indexer = spec.ix_sources.contains(&(layer as u32));

        b = vector(b, &format!("{p}.attn_norm.weight"), n, 1.0);
        b = vector_values(b, &format!("{p}.attn_sinks.weight"), &values(spec.n_head, seed + 20));
        b = matrix(b, &format!("{p}.attn_q_a.weight"), n, spec.q_lora, seed + 1);
        b = vector(b, &format!("{p}.attn_q_a_norm.weight"), spec.q_lora, 1.0);
        b = matrix(b, &format!("{p}.attn_q_b.weight"), spec.q_lora, q_dim, seed + 2);
        b = matrix(b, &format!("{p}.attn_kv.weight"), n, spec.head_dim, seed + 3);
        b = vector(b, &format!("{p}.attn_kv_a_norm.weight"), spec.head_dim, 1.0);
        b = matrix(b, &format!("{p}.attn_output_a.weight"), group_cols, o_width, seed + 4);
        b = matrix(b, &format!("{p}.attn_output_b.weight"), o_width, n, seed + 5);
        if is_source {
            b = matrix(b, &format!("{p}.attn_compressor_kv.weight"), n, spec.head_dim, seed + 6);
            b = vector(b, &format!("{p}.attn_compressor_norm.weight"), spec.head_dim, 1.0);
            if ratio > 1 {
                b = matrix(
                    b,
                    &format!("{p}.attn_compressor_gate.weight"),
                    n,
                    spec.head_dim,
                    seed + 7,
                );
            }
        }
        if is_indexer {
            b = matrix(
                b,
                &format!("{p}.indexer.attn_q_b.weight"),
                spec.q_lora,
                spec.ix_heads * spec.ix_key,
                seed + 8,
            );
            b = matrix(b, &format!("{p}.indexer.proj.weight"), n, spec.ix_heads, seed + 9);
            if is_source {
                b = matrix(
                    b,
                    &format!("{p}.indexer.attn_k.weight"),
                    spec.head_dim,
                    spec.ix_key,
                    seed + 10,
                );
                b = vector_values(
                    b,
                    &format!("{p}.indexer.k_norm.weight"),
                    &vec![1.0; spec.ix_key],
                );
            }
        }
        b = matrix(b, &format!("{p}.hc_attn_fn.weight"), wide, n_mix, seed + 11);
        b = vector(b, &format!("{p}.hc_attn_base.weight"), n_mix, 0.0);
        b = vector(b, &format!("{p}.hc_attn_scale.weight"), 3, 0.1);
        b = matrix(b, &format!("{p}.hc_ffn_fn.weight"), wide, n_mix, seed + 12);
        b = vector(b, &format!("{p}.hc_ffn_base.weight"), n_mix, 0.0);
        b = vector(b, &format!("{p}.hc_ffn_scale.weight"), 3, 0.1);
        b = vector(b, &format!("{p}.ffn_norm.weight"), n, 1.0);
        b = matrix(b, &format!("{p}.ffn_gate_inp.weight"), n, spec.n_expert, seed + 13);
        b = vector_values(b, &format!("{p}.exp_probs_b.bias"), &values(spec.n_expert, seed + 21));
        b = vector(b, &format!("{p}.exp_probs_b_vl.bias"), spec.n_expert, 0.0);
        b = matrix(b, &format!("{p}.ffn_gate_shexp.weight"), n, spec.ff, seed + 14);
        b = matrix(b, &format!("{p}.ffn_up_shexp.weight"), n, spec.ff, seed + 15);
        b = matrix(b, &format!("{p}.ffn_down_shexp.weight"), spec.ff, n, seed + 16);
        b = b.tensor_f32(
            &format!("{p}.ffn_gate_exps.weight"),
            &[n as u64, spec.ff as u64, spec.n_expert as u64],
            &values(n * spec.ff * spec.n_expert, seed + 17),
        );
        b = b.tensor_f32(
            &format!("{p}.ffn_up_exps.weight"),
            &[n as u64, spec.ff as u64, spec.n_expert as u64],
            &values(n * spec.ff * spec.n_expert, seed + 18),
        );
        b = b.tensor_f32(
            &format!("{p}.ffn_down_exps.weight"),
            &[spec.ff as u64, n as u64, spec.n_expert as u64],
            &values(spec.ff * n * spec.n_expert, seed + 19),
        );
    }
    b
}

fn open_model(path: &Path, opts: DeepSeek41Options, context: u32) -> Result<DeepSeek41, OpenError> {
    let gguf = Gguf::open(path).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    DeepSeek41::new(gguf, tokenizer, "ds4-test", opts, context)
}

fn tokenizer_from(path: &Path) -> Tokenizer {
    let gguf = Gguf::open(path).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

/// Loading and option checks of `DeepSeek41::new`, with no device.
#[test]
fn the_runtime_model_loads_and_refuses_bad_options_without_a_device() {
    let dir = common::TempDir::new("ds4-runtime-load");
    let path = dir.file("tiny.gguf", &builder(&Spec::tiny()).build());

    let model = open_model(&path, DeepSeek41Options::default(), u32::MAX).unwrap();
    let config = model.config();
    assert_eq!(config.n_layer, 4);
    assert_eq!(config.n_vocab, 256);
    assert_eq!(model.vocab(), 256);
    assert_eq!(model.devices(), 1);
    assert_eq!(model.max_rows(), PREFILL_CHUNK_ROWS);
    assert_eq!(model.logit_rows(), PREFILL_CHUNK_ROWS);
    assert_eq!(model.draft_rows(), 0);
    let cache = model.prefix_cache().expect("the runtime declares its sequence checkpoints");
    assert!(cache.checkpoint_bytes.iter().all(|&bytes| bytes > 0));
    assert_eq!(cache.tails_per_slot, Some(1));
    let durable = model.durable(ENTRY_CELLS).expect("pages and checkpoints go to the SSD cache");
    assert_eq!(durable.page_bytes, vec![page_bytes(config)]);
    assert_eq!(durable.state_bytes, cache.checkpoint_bytes);
    assert!(model.far_pages().is_none());
    assert_eq!(model.card().context_length, 128, "the context is clamped to n_ctx");
    let layout = model.page_layout(ENTRY_CELLS);
    assert_eq!(layout.bytes_per_page(0), page_bytes(config));
    assert_eq!(model.page_entry(3), 3 | (1 << 31));
    assert_eq!(model.layout().layers.len(), 4);

    // Options outside what the minimal runtime accepts are named errors.
    let bad_rows = DeepSeek41Options { max_rows: 0, ..Default::default() };
    let err = open_model(&path, bad_rows, 128).unwrap_err();
    assert!(matches!(err, OpenError::Choice(_)), "{err}");

    let too_many = DeepSeek41Options { max_rows: PREFILL_MAX_ROWS + 1, ..Default::default() };
    let err = open_model(&path, too_many, 128).unwrap_err();
    assert!(matches!(err, OpenError::Choice(_)), "{err}");

    let no_slots = DeepSeek41Options { max_slots: 0, ..Default::default() };
    let err = open_model(&path, no_slots, 128).unwrap_err();
    assert!(matches!(err, OpenError::Choice(_)), "{err}");

    // An unknown architecture key is refused by the configuration.
    let bad_key = dir
        .file("bad-key.gguf", &builder(&Spec::tiny()).u32("deepseek41.something_new", 1).build());
    let tokenizer = tokenizer_from(&path);
    let gguf = Gguf::open(&bad_key).unwrap();
    let result: Result<DeepSeek41, OpenError> =
        DeepSeek41::new(gguf, tokenizer, "ds4-test", Default::default(), 128);
    let err = result.unwrap_err();
    assert!(matches!(err, OpenError::File(_)), "{err}");
    assert!(err.to_string().contains("deepseek41.something_new"), "{err}");

    // Missing metadata is refused too.
    let missing = GgufBuilder::new()
        .str("general.architecture", "deepseek41")
        .u32("deepseek41.block_count", 4)
        .build();
    let missing = dir.file("missing.gguf", &missing);
    let tokenizer = tokenizer_from(&path);
    let gguf = Gguf::open(&missing).unwrap();
    let result: Result<DeepSeek41, OpenError> =
        DeepSeek41::new(gguf, tokenizer, "ds4-test", Default::default(), 128);
    let err = result.unwrap_err();
    assert!(matches!(err, OpenError::File(_)), "{err}");
}

/// `Model::open` refuses configurations the kernels cannot run before it
/// loads any weight into VRAM.
#[test]
fn open_refuses_bad_context_and_geometry() {
    let Some(device) = common::gpu::gpu().cloned() else { return };
    let dir = common::TempDir::new("ds4-runtime-open");
    let path = dir.file("tiny.gguf", &builder(&Spec::tiny()).build());
    let model = open_model(&path, DeepSeek41Options::default(), 128).unwrap();

    let kernels = Kernels::load(&device).unwrap();
    let stream = Stream::new(&device, 0).unwrap();
    let mut ledger = Ledger::new("CUDA0-test", device.mem_info().unwrap().total);
    let ram = PinnedRam::new(1 << 30);

    let mut open = |cells_per_page: u32, pages: u32| {
        let cx = DeviceContext {
            index: 0,
            devices: 1,
            device: &device,
            kernels: &kernels,
            stream: &stream,
            ledger: &mut ledger,
            max_rows: model.max_rows(),
            max_slots: 1,
            pages,
            cells_per_page,
            table_stride: 1,
            checkpoints: 0,
            ram: &ram,
        };
        match model.open(cx) {
            Ok(_) => panic!("the tiny geometry is not runnable by the DeepSeek-V4.1 kernels"),
            Err(error) => error,
        }
    };

    let error = open(ENTRY_CELLS, 1);
    assert!(error.to_string().contains("64 heads of 512"), "{error}");

    let error = open(64, 1);
    assert!(error.to_string().contains("pages of 64 cells"), "{error}");

    let error = open(ENTRY_CELLS, 0);
    assert!(error.to_string().contains("no pages"), "{error}");
}

/// The synthetic model and the buffers the runtime would own for one device.
struct Rig {
    device: Device,
    stream: Stream,
    kernels: Kernels,
    model: Box<dyn DeviceModel>,
    tables: DeviceBuffer,
    pages: DeviceBuffer,
    links: Links,
    page_entry: u32,
    bytes_per_page: u64,
    n_vocab: usize,
    step: u64,
    asks: std::sync::atomic::AtomicU64,
    share: std::sync::atomic::AtomicU32,
}

impl Rig {
    fn open(device: &Device, model: &DeepSeek41) -> Self {
        let kernels = Kernels::load(device).unwrap();
        let stream = Stream::new(device, 0).unwrap();
        let mut ledger = Ledger::new("CUDA0-test", device.mem_info().unwrap().total);
        let ram = PinnedRam::new(1 << 30);
        let page_layout = model.page_layout(ENTRY_CELLS);
        let bytes_per_page = page_layout.bytes_per_page(0);
        assert_eq!(bytes_per_page, page_bytes(model.config()));
        let pages = 1u32;
        let table_stride = 1u32;
        let links = Links::single();
        let part = {
            let cx = DeviceContext {
                index: 0,
                devices: 1,
                device,
                kernels: &kernels,
                stream: &stream,
                ledger: &mut ledger,
                max_rows: model.max_rows(),
                max_slots: 1,
                pages,
                cells_per_page: ENTRY_CELLS,
                table_stride,
                checkpoints: 0,
                ram: &ram,
            };
            model.open(cx).unwrap()
        };
        let tables = DeviceBuffer::new(device, 16).unwrap();
        let page_entry = model.page_entry(0);
        let mut table_bytes = [0u8; 16];
        table_bytes[..4].copy_from_slice(&page_entry.to_le_bytes());
        tables.write(0, &table_bytes).unwrap();
        let pages_buffer = DeviceBuffer::new(device, bytes_per_page * u64::from(pages)).unwrap();
        pages_buffer.write(0, &vec![0u8; (bytes_per_page * u64::from(pages)) as usize]).unwrap();
        Self {
            device: device.clone(),
            stream,
            kernels,
            model: part,
            tables,
            pages: pages_buffer,
            links,
            page_entry,
            bytes_per_page,
            n_vocab: model.vocab() as usize,
            step: 0,
            asks: std::sync::atomic::AtomicU64::new(0),
            share: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Runs `tokens` from `position` in slot 0 as one step, with the logits of
    /// every row wanted, and returns them row after row.
    fn run(&mut self, position: u32, tokens: &[u32]) -> Vec<f32> {
        let rows = tokens.len() as u32;
        let entry = self.page_entry;
        let mut record = vec![0u8; 1 << 16];
        let mut writer = RecordWriter::new_with_trees(&mut record, self.step, 1, rows, false)
            .expect("record buffer");
        writer.segment(0, position, rows, true).unwrap();
        for (i, &token) in tokens.iter().enumerate() {
            writer.row(Row { slot: 0, position: position + i as u32, token, context: 0 }).unwrap();
        }
        writer.runs(&[(0, rows)]).unwrap();
        writer
            .updates([TableUpdate { slot: 0, first: 0, count: 1 }].into_iter(), [entry].into_iter())
            .unwrap();
        let used = writer.finish().unwrap();
        let record = RecordView::new(&record[..used]).unwrap();
        let step = StepContext {
            index: 0,
            devices: 1,
            device: &self.device,
            kernels: &self.kernels,
            stream: &self.stream,
            record,
            record_on_device: DevicePtr::NULL,
            tables: self.tables.ptr(),
            table_stride: 1,
            pages: self.pages.ptr(),
            bytes_per_page: self.bytes_per_page,
            links: &self.links,
            image_stage: std::ptr::null(),
            asks: &self.asks,
            share: &self.share,
        };
        let logits = self.model.enqueue(&step).expect("enqueue").expect("logits");
        assert_eq!(logits.stride, self.n_vocab as u32);
        self.stream.synchronize().unwrap();
        let mut faults = Vec::new();
        self.model.sequence_faults(&mut faults);
        assert!(faults.is_empty(), "{faults:?}");
        let bytes = tokens.len() * self.n_vocab * 4;
        let mut pinned = PinnedBuffer::new(&self.device, bytes).unwrap();
        unsafe {
            self.stream.copy_to_host(pinned.as_mut_ptr(), logits.ptr, bytes).unwrap();
        }
        self.stream.synchronize().unwrap();
        self.step += 1;
        floats(&pinned[..bytes])
    }
}

const LOGIT_REL_L2_LIMIT: f64 = 0.1;

/// The logits of one row against the reference's, and the token each picks.
/// Returns the reference's token, which the caller feeds to both sides so the
/// two sequences stay aligned even at a near tie.
fn compare_row(got: &[f32], want: &[f32], what: &str) -> u32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()), "{what}: non-finite runtime logit");
    let error = rel_l2(got, want);
    assert!(
        error <= LOGIT_REL_L2_LIMIT,
        "{what}: logits relative L2 {error:.4} over {LOGIT_REL_L2_LIMIT}"
    );
    let got_token = argmax(got);
    let want_token = argmax(want);
    assert!(
        got_token == want_token || is_near_best(got_token, want, error),
        "{what}: runtime picked {got_token} behind reference's {want_token}"
    );
    eprintln!("RES row {what}: rel_l2 {error:.4}, pick {got_token}/{want_token}");
    want_token
}

/// Prefill in two steps and two greedy decode steps against the CPU
/// reference, on one CUDA device.
#[test]
fn prefill_and_decode_match_the_reference() {
    let Some(device) = common::gpu::gpu().cloned() else { return };
    let dir = common::TempDir::new("ds4-runtime-gpu");
    let path = dir.file("synthetic.gguf", &builder(&Spec::full()).build());

    let opts = DeepSeek41Options {
        max_rows: 4,
        max_slots: 1,
        row_cache: 0,
        logit_rows: 4,
        ..DeepSeek41Options::default()
    };
    let model = open_model(&path, opts.clone(), 128).unwrap();

    let ref_gguf = Gguf::open(&path).unwrap();
    let config = Config::from_gguf(&ref_gguf).unwrap();
    let weights = Weights::load(&ref_gguf, &config).unwrap();
    let reference = Reference::new(&config, &weights).threads(2);
    let n_vocab = config.n_vocab;

    let mut rig = Rig::open(&device, &model);
    let mut ref_state = SequenceState::new(&config);

    // The prompt is long enough to cross several step boundaries, and ends
    // the prefill at an even position so decode's first row completes a
    // ratio-2 compressor block started in the prefill.
    let prompt = [3u32, 17, 29, 41, 53];
    let mut position = 0u32;

    let first = reference.forward(&mut ref_state, &prompt[..3], LogitRows::All).unwrap();
    let got = rig.run(position, &prompt[..3]);
    for row in 0..3 {
        let want = first.logits_of(row).expect("reference logits");
        let have = &got[row * n_vocab..(row + 1) * n_vocab];
        compare_row(have, want, &format!("prefill 0.{row}"));
    }
    position += 3;

    let second = reference.forward(&mut ref_state, &prompt[3..], LogitRows::All).unwrap();
    let got = rig.run(position, &prompt[3..]);
    for row in 0..2 {
        let want = second.logits_of(row).expect("reference logits");
        let have = &got[row * n_vocab..(row + 1) * n_vocab];
        compare_row(have, want, &format!("prefill 1.{row}"));
    }
    position += 2;
    let mut last_got = got[n_vocab..2 * n_vocab].to_vec();
    let mut last_want = second.logits_of(1).unwrap().to_vec();

    for decode in 0..2 {
        let want_token = compare_row(&last_got, &last_want, &format!("decode {decode}"));
        let step = reference.forward(&mut ref_state, &[want_token], LogitRows::Last).unwrap();
        let got = rig.run(position, &[want_token]);
        let want = step.logits_of(0).expect("reference logits");
        compare_row(&got, want, &format!("decode {decode} next"));
        last_got = got;
        last_want = want.to_vec();
        position += 1;
    }
    eprintln!("RES positions {position}, vocab {n_vocab}");
}
