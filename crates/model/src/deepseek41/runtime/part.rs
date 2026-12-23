//! The device part of one `deepseek41` model: its dense and expert weights in
//! VRAM, the per-slot state (the window pools and the partial compressor
//! inputs), the page pools of the compressed K/V and indexer keys, the tables
//! and the scratch of one row.
//!
//! The minimal runtime runs one row after another on the stream of a single
//! device. Every expert is in VRAM (one slot per expert), the compressed K/V
//! and indexer keys of the pages live in the runtime's page buffer, and the
//! sliding-window K/V lives in a converted-entry slot of its own per sequence
//! slot and layer. The indexer's top-k selection is computed but its chosen
//! cells are not yet handed to the attention kernel (see the TODO in
//! [`Part::enqueue`]); while a row sees at most `top_k` compressed cells every
//! cell is selected and the forward is exact.

use std::sync::Arc;

use ares_core::GgmlType;
use ares_gpu::{
    CacheGeometry, DeviceBuffer as _, DevicePtr, ENTRY_CELLS, Gpu, PinnedBuffer as _, Stream as _,
};
use ares_runtime::{DeviceContext, Logits, ModelError, SequenceFault, StepContext};

use crate::blocks::PAGE_ENTRY;
use crate::blocks::rows::HostTable;
use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::engram::{self, EngramFeed};
use crate::deepseek41::runtime::frame::{
    Frame, LAYER_ITEMS_OFF, LAYER_RANGES_OFF, LAYER_ROW_IDS_OFF, LAYER_ROW_OFF, LAYER_STAGE_BYTES,
};
use crate::deepseek41::runtime::load::{
    DeviceWeights, LayoutPlan, MatInfo, cache_geometry, page_bytes,
};
use crate::deepseek41::runtime::model::DeepSeek41Options;
use crate::deepseek41::runtime::state;
use crate::deepseek41::weights::Weights;
use ares_gpu::DeepSeek41Kernels as _;
use ares_gpu::ExpertKernels as _;
use ares_gpu::Kernels as _;

/// The flags of an attention item that reads converted entries.
const ITEM_CONVERTED: u32 = 1;

/// What one row of the step carries on the host while `Part::enqueue` plans
/// and launches it.
struct RowMeta {
    slot: u32,
    pos: u32,
    token: u32,
    wanted: Option<u32>,
    skip: bool,
}

/// One device's part of a `deepseek41` model.
pub struct Part<B: Gpu> {
    pub config: Config,
    pub context: u32,
    pub max_rows: u32,
    pub max_slots: u32,
    pub table_stride: u32,
    pub pages: u32,
    pub page_bytes: u64,
    pub layout: LayoutPlan,
    pub geo: CacheGeometry,
    pub checkpoint_bytes: u64,
    pub pinned_bytes: u64,
    weights: DeviceWeights<B>,
    frame: Frame,
    ds4: B::DeepSeek41Kernels,
    experts: B::ExpertKernels,
    faults: Vec<SequenceFault>,
    scratch: B::DeviceBuffer,
    pending: B::DeviceBuffer,
    pending_offsets: Vec<Option<u64>>,
    pending_slot_bytes: u64,
    window_pools: B::DeviceBuffer,
    window_tables: B::DeviceBuffer,
    key_tables: B::DeviceBuffer,
    key_host: Vec<u32>,
    keys_stage: B::PinnedBuffer,
    slot_table: B::DeviceBuffer,
    row_stage: B::PinnedBuffer,
    row_stage_dev: B::DeviceBuffer,
    embed_stage: B::PinnedBuffer,
    embed_dev: B::DeviceBuffer,
    engram_stage: Option<B::PinnedBuffer>,
    engram_dev: Option<B::DeviceBuffer>,
    engram: EngramFeed,
    engram_row_bytes: u64,
    positions_stage: B::PinnedBuffer,
    positions_dev: B::DeviceBuffer,
    rot_stage: B::PinnedBuffer,
    rot_dev: B::DeviceBuffer,
    rows: Arc<HostTable>,
    slot_next: Vec<Option<u32>>,
    kv_offsets: Vec<u64>,
    key_offsets: Vec<u64>,
}

fn put_u32(buf: &mut [u8], at: usize, value: u32) {
    buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn key_table_bytes(max_slots: u32, table_stride: u32) -> usize {
    (max_slots as usize * table_stride as usize * 4).max(16)
}

impl<B: Gpu> std::fmt::Debug for Part<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41Part")
            .field("layers", &self.config.n_layer)
            .field("slots", &self.max_slots)
            .field("pages", &self.pages)
            .field("page_bytes", &self.page_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Gpu> Part<B> {
    /// Opens the part of a CUDA device: loads its dense and expert weights
    /// and allocates its state, pools, tables and scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        gguf: &ares_gguf::Gguf,
        config: &Config,
        layout: &LayoutPlan,
        opts: &DeepSeek41Options,
        context: u32,
        rows: &Arc<HostTable>,
        cx: &mut DeviceContext<'_, B>,
    ) -> Result<Self, ModelError> {
        let a = &config.attention;
        let bad = |what: String| ModelError::Invalid(format!("DeepSeek-V4.1 runtime: {what}"));
        if context == 0 || context as usize > config.n_ctx {
            return Err(bad(format!("context {context} is outside 1..={}", config.n_ctx)));
        }
        if cx.cells_per_page != ENTRY_CELLS {
            return Err(bad(format!(
                "pages of {} cells; the DeepSeek-V4.1 kernels need {ENTRY_CELLS}",
                cx.cells_per_page
            )));
        }
        if cx.pages == 0 {
            return Err(bad("the page pool has no pages".into()));
        }
        if cx.max_slots == 0 || cx.max_rows == 0 {
            return Err(bad("a part needs at least one slot and one row".into()));
        }
        if a.n_head != 64 || a.head_dim != 512 || !a.head_dim.is_multiple_of(32) {
            return Err(bad(format!(
                "the attention kernels need 64 heads of 512 values, got {} of {}",
                a.n_head, a.head_dim
            )));
        }
        if a.rope_dim != 64 {
            return Err(bad(format!("the attention kernels rotate 64 values, got {}", a.rope_dim)));
        }
        if a.indexer.n_head != 32 || a.indexer.key_dim != 128 {
            return Err(bad(format!(
                "the indexer kernels need 32 heads of 128 values, got {} of {}",
                a.indexer.n_head, a.indexer.key_dim
            )));
        }
        if a.sliding_window == 0 || a.sliding_window > ENTRY_CELLS as usize {
            return Err(bad(format!(
                "a sliding window of {} cells does not fit a {ENTRY_CELLS}-cell entry",
                a.sliding_window
            )));
        }
        if config.hyper_connection.count > 8 {
            return Err(bad(format!(
                "the hyper-connection kernels take up to 8 streams, got {}",
                config.hyper_connection.count
            )));
        }
        if a.q_lora_rank > 2048 || !a.q_lora_rank.is_multiple_of(32) {
            return Err(bad(format!(
                "the finishing kernel needs a q_lora_rank of a multiple of 32 at most 2048, got {}",
                a.q_lora_rank
            )));
        }
        if !config.n_embd.is_multiple_of(32) {
            return Err(bad(format!("embedding width {} is not a multiple of 32", config.n_embd)));
        }
        if let Some(e) = &config.engram
            && (e.row_dim == 0 || e.row_dim % 32 != 0 || e.row_dim > 256)
        {
            return Err(bad(format!(
                "the Engram row width {} is not a multiple of 32 at most 256",
                e.row_dim
            )));
        }
        let max_rows = cx.max_rows.max(opts.max_rows).max(1);
        let max_slots = cx.max_slots.max(opts.max_slots.max(1));
        let table_stride = cx.table_stride.max(1);
        let pages = cx.pages;
        let geo = cache_geometry(config);
        let page_bytes = page_bytes(config);
        let checkpoint_bytes = state::SlotState::checkpoint_bytes(config)
            .map_err(|e| bad(format!("the sequence state layout: {e}")))?;
        let frame = Frame::new(config, &layout.layers[0].expert_shape, max_rows)?;

        for layer in &layout.layers {
            layer.expert_shape.check().map_err(|e| bad(format!("expert shape: {e}")))?;
        }
        let weights_file =
            Weights::load(gguf, config).map_err(|e| ModelError::Invalid(e.to_string()))?;
        let weights = DeviceWeights::load(cx.device, &weights_file, layout, cx.ledger)?;
        drop(weights_file);

        // The per-slot compressor inputs of the ratio-2 source layers.
        let mut pending_offsets = vec![None; config.n_layer];
        let mut pending_slot_bytes = 0u64;
        for (layer, &ratio) in a.compress_ratios.iter().enumerate() {
            if ratio > 1 && a.is_kv_source(layer) {
                let bytes = (ratio - 1) as u64 * config.n_embd as u64 * 4;
                let at = pending_slot_bytes.next_multiple_of(64);
                pending_offsets[layer] = Some(at);
                pending_slot_bytes = at + bytes;
            }
        }
        let pending_bytes = (pending_slot_bytes * max_slots as u64).max(64);
        let window_bytes =
            (config.n_layer as u64 * max_slots as u64 * layout.kv_entry_bytes).max(64);
        let window_tables_bytes = (max_slots as u64 * 4).max(16);
        let key_bytes = key_table_bytes(max_slots, table_stride);
        let slot_table_bytes = (config.experts.count as u64 * 4).max(16);
        let row_stage_bytes =
            (max_rows as u64 * config.n_layer as u64 * LAYER_STAGE_BYTES as u64).max(64);
        let embed_bytes = (max_rows as u64 * config.n_embd as u64 * 4).max(64);
        let engram_row_bytes = config.engram.as_ref().map_or(0, |e| {
            e.layers.len() as u64 * (e.cols() as u64 * engram::row_bytes(e).unwrap_or(0) as u64)
        });
        let engram_bytes = max_rows as u64 * engram_row_bytes;
        let scalar_bytes = (max_rows as u64 * 4).max(16);
        let total = pending_bytes
            + window_bytes
            + window_tables_bytes
            + key_bytes as u64
            + slot_table_bytes
            + row_stage_bytes
            + embed_bytes
            + if engram_bytes > 0 { engram_bytes } else { 0 }
            + scalar_bytes * 2
            + frame.bytes;
        cx.ledger.reserve("DeepSeek-V4.1 runtime buffers", total)?;

        let device = cx.device;
        let pending = B::DeviceBuffer::new(device, pending_bytes)?;
        pending.write(0, &vec![0u8; pending_bytes as usize])?;
        let window_pools = B::DeviceBuffer::new(device, window_bytes)?;
        let window_tables = B::DeviceBuffer::new(device, window_tables_bytes)?;
        let mut window_entries = Vec::with_capacity(max_slots as usize * 4);
        for slot in 0..max_slots {
            window_entries.extend_from_slice(&(slot | PAGE_ENTRY).to_le_bytes());
        }
        window_tables.write(0, &window_entries)?;
        let key_tables = B::DeviceBuffer::new(device, key_bytes as u64)?;
        key_tables.write(0, &vec![0u8; key_bytes])?;
        let keys_stage = B::PinnedBuffer::new(device, key_bytes)?;
        let key_host = vec![0u32; max_slots as usize * table_stride as usize];
        let slot_table = B::DeviceBuffer::new(device, slot_table_bytes)?;
        let mut entries = Vec::with_capacity(config.experts.count * 4);
        for expert in 0..config.experts.count as i32 {
            entries.extend_from_slice(&expert.to_le_bytes());
        }
        slot_table.write(0, &entries)?;
        let row_stage = B::PinnedBuffer::new(device, row_stage_bytes as usize)?;
        let row_stage_dev = B::DeviceBuffer::new(device, row_stage_bytes)?;
        let embed_stage = B::PinnedBuffer::new(device, embed_bytes as usize)?;
        let embed_dev = B::DeviceBuffer::new(device, embed_bytes)?;
        let (engram_stage, engram_dev) = if config.engram.is_some() && engram_bytes > 0 {
            (
                Some(B::PinnedBuffer::new(device, engram_bytes as usize)?),
                Some(B::DeviceBuffer::new(device, engram_bytes)?),
            )
        } else {
            (None, None)
        };
        let positions_stage = B::PinnedBuffer::new(device, scalar_bytes as usize)?;
        let positions_dev = B::DeviceBuffer::new(device, scalar_bytes)?;
        let rot_stage = B::PinnedBuffer::new(device, scalar_bytes as usize)?;
        let rot_dev = B::DeviceBuffer::new(device, scalar_bytes)?;
        let scratch = B::DeviceBuffer::new(device, frame.bytes)?;

        let ds4 = <B::DeepSeek41Kernels as ares_gpu::DeepSeek41Kernels<B>>::load(device)?;
        let experts = <B::ExpertKernels as ares_gpu::ExpertKernels<B>>::load(device)?;
        let engram = EngramFeed::open(gguf, config, opts.row_cache, max_slots, &[])
            .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;

        let mut kv_offsets = Vec::with_capacity(layout.sources);
        let mut key_offsets = Vec::with_capacity(layout.sources);
        let entry_bytes = layout.kv_entry_bytes;
        let key_slot = layout.key_slot_bytes;
        let kv_total = layout.sources as u64 * pages as u64 * entry_bytes;
        for s in 0..layout.sources {
            kv_offsets.push(s as u64 * pages as u64 * entry_bytes);
            key_offsets.push(kv_total + s as u64 * pages as u64 * key_slot);
        }
        let pinned_staging =
            embed_bytes + row_stage_bytes + engram_bytes + key_bytes as u64 + scalar_bytes * 2;
        let pinned_bytes =
            pinned_staging + engram::most_bytes(config.engram.as_ref(), opts.row_cache, max_rows);
        Ok(Self {
            config: config.clone(),
            context,
            max_rows,
            max_slots,
            table_stride,
            pages,
            page_bytes,
            layout: layout.clone(),
            geo,
            checkpoint_bytes,
            pinned_bytes,
            weights,
            frame,
            ds4,
            experts,
            faults: Vec::new(),
            scratch,
            pending,
            pending_offsets,
            pending_slot_bytes,
            window_pools,
            window_tables,
            key_tables,
            key_host,
            keys_stage,
            slot_table,
            row_stage,
            row_stage_dev,
            embed_stage,
            embed_dev,
            engram_stage,
            engram_dev,
            engram,
            engram_row_bytes,
            positions_stage,
            positions_dev,
            rot_stage,
            rot_dev,
            rows: rows.clone(),
            slot_next: vec![None; max_slots as usize],
            kv_offsets,
            key_offsets,
        })
    }

    /// The faults found in the step enqueued last.
    pub fn take_faults(&mut self, out: &mut Vec<SequenceFault>) {
        out.append(&mut self.faults);
    }

    /// Drops the faults of a failed step.
    pub fn clear_faults(&mut self) {
        self.faults.clear();
    }

    fn at(&self, offset: u64) -> DevicePtr {
        self.scratch.ptr().offset(offset)
    }

    fn dense(&self, at: u64) -> DevicePtr {
        self.weights.dense_at(at)
    }

    fn mat(&self, m: &MatInfo) -> DevicePtr {
        self.weights.mat(m)
    }

    fn pending_ptr(&self, slot: u32, layer: usize) -> Option<DevicePtr> {
        let at = self.pending_offsets[layer]?;
        Some(self.pending.ptr().offset(slot as u64 * self.pending_slot_bytes + at))
    }

    fn window_pool_base(&self, layer: usize) -> DevicePtr {
        let entry = self.layout.kv_entry_bytes;
        self.window_pools.ptr().offset(layer as u64 * self.max_slots as u64 * entry)
    }

    fn source_index(&self, layer: usize) -> Option<usize> {
        let a = &self.config.attention;
        let source = (*a.kv_source_of.get(layer)?)?;
        a.kv_source_layers.iter().position(|&l| l == source)
    }

    fn source_pool(&self, pages: DevicePtr, layer: usize) -> Option<DevicePtr> {
        let index = self.source_index(layer)?;
        Some(pages.offset(self.kv_offsets[index]))
    }

    fn key_pool(&self, pages: DevicePtr, layer: usize) -> Option<DevicePtr> {
        let a = &self.config.attention;
        let index = a.kv_source_layers.iter().position(|&l| l == layer)?;
        Some(pages.offset(self.key_offsets[index]))
    }

    fn matvec(
        &self,
        step: &StepContext<'_, B>,
        mat: &MatInfo,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        self.matvec_raw(step, mat.ty, self.mat(mat), mat.n_in, mat.n_out, x, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_raw(
        &self,
        step: &StepContext<'_, B>,
        ty: GgmlType,
        w: DevicePtr,
        n_in: u32,
        n_out: u32,
        x: DevicePtr,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let act = self.at(self.frame.act);
        // SAFETY: `x` is a row of `n_in` f32 values, `act` is the scratch
        // sized for the widest input, and the kernel writes the prepared form
        // before the product reads it on the same stream.
        unsafe {
            step.kernels.quantize_activations(step.stream, x, act, n_in, 1)?;
            step.kernels.matvec(step.stream, ty, w, act, y, n_in, n_out, 1)?;
        }
        Ok(())
    }

    /// Builds the token rotary table into the scratch table for the layer's
    /// compression ratio class (`compressed`: the compressed frequencies).
    fn rope_table(
        &self,
        step: &StepContext<'_, B>,
        compressed: bool,
        positions: DevicePtr,
        indexer: bool,
    ) -> Result<(), ModelError> {
        let a = &self.config.attention;
        let s = &a.rope_scaling;
        let (base, original) = if compressed {
            (a.compress_rope_freq_base, s.original_context as u32)
        } else {
            (a.rope_freq_base, 0)
        };
        let table = self.at(self.frame.rope);
        // SAFETY: `positions` holds one i32 position, `table` has room for
        // `rot/2` float2 pairs, both on the stream's device.
        unsafe {
            if indexer {
                self.ds4.indexer_rope_table(
                    step.stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    1,
                    base,
                    s.factor,
                    original,
                    s.beta_fast,
                    s.beta_slow,
                )?;
            } else {
                self.ds4.rope_table(
                    step.stream,
                    positions,
                    table,
                    a.rope_dim as u32,
                    1,
                    base,
                    s.factor,
                    original,
                    s.beta_fast,
                    s.beta_slow,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueues one step of up to `max_rows` rows on the stream.
    pub fn enqueue(&mut self, step: &StepContext<'_, B>) -> Result<Option<Logits>, ModelError> {
        let record = &step.record;
        self.faults.clear();
        let rows = record.rows() as usize;
        if rows > self.max_rows as usize {
            return Err(ModelError::Invalid(format!(
                "a step of {rows} rows; this part holds {}",
                self.max_rows
            )));
        }
        if record.drafts_only()
            || (0..record.segments())
                .any(|i| record.tree(i) || record.replay(i) || record.model_drafts(i))
        {
            return Err(ModelError::Invalid(
                "DeepSeek-V4.1 minimal runtime: draft windows, draft trees and replay are not supported"
                    .into(),
            ));
        }
        if step.bytes_per_page != self.page_bytes {
            return Err(ModelError::Invalid(format!(
                "the page pool holds {} bytes a page, the runtime gave {}",
                self.page_bytes, step.bytes_per_page
            )));
        }
        let n = self.config.n_embd as u32;
        let n_layer = self.config.n_layer;
        let n_vocab = self.config.n_vocab as u32;

        // Apply the page-table changes to the key-table mirror. The key
        // kernels take plain slots, while the attention kernels take the
        // entry with PAGE_ENTRY set, so the mirror is masked.
        for (update, range) in record.table_updates() {
            let first = update.first as usize;
            let count = update.count as usize;
            if update.slot >= self.max_slots || first + count > self.table_stride as usize {
                return Err(ModelError::Invalid(format!(
                    "page-table update {update:?} is outside {} slots of {} entries",
                    self.max_slots, self.table_stride
                )));
            }
            for (j, at) in range.enumerate() {
                let entry = record.entry(at);
                let page = entry & !PAGE_ENTRY;
                if page >= self.pages {
                    return Err(ModelError::Invalid(format!(
                        "page-table entry {entry:#x} names page {page}, the pool has {}",
                        self.pages
                    )));
                }
                self.key_host[update.slot as usize * self.table_stride as usize + first + j] = page;
            }
        }
        let key_bytes = self.key_host.len() * 4;
        {
            let dst = &mut self.keys_stage[..key_bytes];
            for (i, &word) in self.key_host.iter().enumerate() {
                dst[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the pinned buffer holds `key_bytes` bytes and is not changed
        // until this step has run; the device table has the same size.
        unsafe {
            step.stream.copy_from_host(
                self.key_tables.ptr(),
                self.keys_stage.as_ptr(),
                key_bytes,
            )?;
        }
        if rows == 0 {
            return Ok(None);
        }

        // Which rows want logits, in the record's run order.
        let mut wanted = vec![None; rows];
        let mut ordinal = 0u32;
        for run in 0..record.runs() {
            let (first, count) = record.run(run);
            for off in 0..count {
                let r = (first + off) as usize;
                if r >= rows {
                    return Err(ModelError::Invalid(format!(
                        "a logit run names row {r} past {rows} rows"
                    )));
                }
                if wanted[r].is_none() {
                    wanted[r] = Some(ordinal);
                    ordinal += 1;
                }
            }
        }

        let mut expected = self.slot_next.clone();
        let mut metas: Vec<RowMeta> = Vec::with_capacity(rows);
        for (r, wanted_row) in wanted.iter().copied().enumerate().take(rows) {
            let row = record.row(r as u32);
            if row.slot as usize >= self.max_slots as usize {
                return Err(ModelError::Invalid(format!(
                    "row {r} names slot {}, this part has {}",
                    row.slot, self.max_slots
                )));
            }
            if row.token >= n_vocab {
                return Err(ModelError::Invalid(format!(
                    "row {r} names token {} of a vocabulary of {n_vocab}",
                    row.token
                )));
            }
            if row.position as usize >= self.context as usize {
                return Err(ModelError::Invalid(format!(
                    "row {r} is at cell {} beyond the context of {}",
                    row.position, self.context
                )));
            }
            let mut skip = false;
            if row.position != 0 {
                match expected[row.slot as usize] {
                    Some(next) if next == row.position => {}
                    _ => {
                        let state = expected[row.slot as usize]
                            .map_or_else(|| "nothing".to_owned(), |p| p.to_string());
                        SequenceFault::add_to(
                            &mut self.faults,
                            SequenceFault::new(
                                row.slot,
                                format!(
                                    "the row starts at cell {} and the slot's sequence expects {state}",
                                    row.position
                                ),
                            ),
                        );
                        skip = true;
                    }
                }
            }
            if !skip {
                expected[row.slot as usize] = Some(row.position + 1);
            }
            metas.push(RowMeta {
                slot: row.slot,
                pos: row.position,
                token: row.token,
                wanted: wanted_row,
                skip,
            });
        }

        // TODO(phase4-runtime): wire the indexer's top-k selection to the
        // attention range list. The score/candidate/select kernels exist in
        // `DeepSeek41Kernels`, but the selected cells must become an on-device
        // list of `(start, end, before)` ranges (the sparse attention kernel
        // does not take a cell-index list). Until then a row that reads more
        // compressed cells than top_k is refused by name; up to top_k every
        // cell is selected, which is exact.
        let top_k = self.config.attention.indexer.top_k;
        for meta in metas.iter().filter(|m| !m.skip) {
            for (layer, &ratio) in self.config.attention.compress_ratios.iter().enumerate() {
                if ratio == 0 {
                    continue;
                }
                let cells = (meta.pos as usize + 1) / ratio;
                if cells > top_k {
                    return Err(ModelError::Invalid(format!(
                        "DeepSeek-V4.1 indexer top-k selection of {cells} compressed cells at \
                         position {} (layer {layer}) is not wired to the attention ranges yet \
                         (top_k {top_k}); the minimal runtime is exact only while every row sees \
                         at most {top_k} compressed cells",
                        meta.pos
                    )));
                }
            }
        }

        // Stage the token embeddings in the host-pinned buffer.
        let embed_row = n as usize * 4;
        let mut decoded = vec![0.0f32; n as usize];
        for (r, meta) in metas.iter().enumerate() {
            self.rows
                .decode(meta.token, &mut decoded)
                .map_err(|e| ModelError::Invalid(e.to_string()))?;
            let at = r * embed_row;
            for (j, &v) in decoded.iter().enumerate() {
                self.embed_stage[at + 4 * j..at + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        // Stage the Engram rows of every non-skipped row (the feed advances as
        // the tokens are asked, in the row order of the step).
        if self.config.engram.is_some() {
            let row_bytes = self.engram_row_bytes as usize;
            for (r, meta) in metas.iter_mut().enumerate() {
                if meta.skip {
                    continue;
                }
                let slot = meta.slot;
                if let Some(fault) = self
                    .engram
                    .begin_sequence(slot, meta.pos)
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?
                {
                    SequenceFault::add_to(&mut self.faults, fault);
                    meta.skip = true;
                    continue;
                }
                self.engram
                    .ask(&[(slot, &[meta.token])])
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                while !self.engram.is_done() {
                    self.engram.poll();
                    std::thread::yield_now();
                }
                let staged = self
                    .engram
                    .rows()
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                let layers = self.config.engram.as_ref().map_or(0, |e| e.layers.len());
                let layer_bytes = (self.engram_row_bytes as usize) / layers.max(1);
                for layer_index in 0..layers {
                    let bytes = staged
                        .layer(layer_index)
                        .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
                    if bytes.len() != layer_bytes {
                        return Err(ModelError::Invalid(format!(
                            "Engram layer {layer_index} staged {} bytes, expected {layer_bytes}",
                            bytes.len()
                        )));
                    }
                    let at = r * row_bytes + layer_index * layer_bytes;
                    self.engram_stage
                        .as_mut()
                        .expect("Engram staging exists when Engram is configured")
                        [at..at + layer_bytes]
                        .copy_from_slice(bytes);
                }
                self.engram
                    .advance(slot, &[meta.token])
                    .map_err(|e| ModelError::Invalid(format!("Engram feed: {e}")))?;
            }
        }

        // Stage the attention descriptions, positions and rotary positions.
        let window_cap = self.config.attention.sliding_window;
        for (r, meta) in metas.iter().enumerate() {
            let pos = meta.pos;
            let slot = meta.slot;
            let window_rows = (pos as usize + 1).min(window_cap) as u32;
            let row_base = r * n_layer * LAYER_STAGE_BYTES;
            let pos_at = r * 4;
            self.positions_stage[pos_at..pos_at + 4].copy_from_slice(&pos.to_le_bytes());
            let rot = (pos / 2) * 2;
            self.rot_stage[pos_at..pos_at + 4].copy_from_slice(&rot.to_le_bytes());
            for layer in 0..n_layer {
                let base = row_base + layer * LAYER_STAGE_BYTES;
                let stage = &mut self.row_stage[base..base + LAYER_STAGE_BYTES];
                stage.fill(0);
                let ratio = self.config.attention.compress_ratios[layer];
                let cells = (pos as usize + 1).checked_div(ratio).unwrap_or(0);
                let n_slots = if ratio > 0 && cells > 0 { 2 } else { 1 };
                // Window item (piece 0).
                let write_item = |buf: &mut [u8],
                                  at: usize,
                                  table: u32,
                                  ranges_off: u32,
                                  total: u32,
                                  slot_piece: u32| {
                    let values = [
                        table,
                        0, // row0
                        1, // n_rows
                        0, // kv_head
                        ranges_off,
                        1, // n_ranges
                        total,
                        ITEM_CONVERTED,
                        slot_piece,
                        0, // swap_tile
                        0, // swap_entry
                        0, // window
                    ];
                    for (i, v) in values.into_iter().enumerate() {
                        put_u32(buf, at + 4 * i, v);
                    }
                };
                write_item(stage, LAYER_ITEMS_OFF, slot, 0, window_rows, 0);
                if n_slots == 2 {
                    write_item(
                        stage,
                        LAYER_ITEMS_OFF + 48,
                        slot * self.table_stride,
                        3,
                        cells as u32,
                        1,
                    );
                }
                // Ranges: window [0, window_rows), compressed [0, cells).
                put_u32(stage, LAYER_RANGES_OFF, 0);
                put_u32(stage, LAYER_RANGES_OFF + 4, window_rows);
                put_u32(stage, LAYER_RANGES_OFF + 8, 0);
                if n_slots == 2 {
                    put_u32(stage, LAYER_RANGES_OFF + 12, 0);
                    put_u32(stage, LAYER_RANGES_OFF + 16, cells as u32);
                    put_u32(stage, LAYER_RANGES_OFF + 20, 0);
                }
                // AttnRow: table, pos, slot_base, n_slots.
                put_u32(stage, LAYER_ROW_OFF, slot * self.table_stride);
                put_u32(stage, LAYER_ROW_OFF + 4, pos);
                put_u32(stage, LAYER_ROW_OFF + 8, 0);
                put_u32(stage, LAYER_ROW_OFF + 12, n_slots as u32);
                // row_ids[0] = 0
                put_u32(stage, LAYER_ROW_IDS_OFF, 0);
            }
        }

        // Upload the staged inputs once, before any row's kernels.
        let embed_bytes = (rows * n as usize * 4) as u64;
        let stage_bytes = (rows * n_layer * LAYER_STAGE_BYTES) as u64;
        let rows_bytes = (rows * 4) as u64;
        let engram_bytes =
            if self.config.engram.is_some() { (rows as u64) * self.engram_row_bytes } else { 0 };
        // SAFETY: every source is pinned memory filled above and not rewritten
        // until this step has run; every destination has the same size.
        unsafe {
            step.stream.copy_from_host(
                self.embed_dev.ptr(),
                self.embed_stage.as_ptr(),
                embed_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.row_stage_dev.ptr(),
                self.row_stage.as_ptr(),
                stage_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.positions_dev.ptr(),
                self.positions_stage.as_ptr(),
                rows_bytes as usize,
            )?;
            step.stream.copy_from_host(
                self.rot_dev.ptr(),
                self.rot_stage.as_ptr(),
                rows_bytes as usize,
            )?;
            if engram_bytes > 0 {
                step.stream.copy_from_host(
                    self.engram_dev.as_ref().expect("Engram staging").ptr(),
                    self.engram_stage.as_ref().expect("Engram staging").as_ptr(),
                    engram_bytes as usize,
                )?;
            }
        }
        self.slot_next = expected;

        // Run each row's layers in order on the stream.
        let mut any_wanted = false;
        for (r, meta) in metas.iter().enumerate() {
            if meta.skip {
                continue;
            }
            if meta.wanted.is_some() {
                any_wanted = true;
            }
            self.enqueue_row(step, r, meta, &metas)?;
        }
        if !any_wanted {
            return Ok(None);
        }
        Ok(Some(Logits { ptr: self.at(self.frame.logits), stride: n_vocab, first_token: 0 }))
    }

    /// The forward pass of one row through every layer.
    fn enqueue_row(
        &self,
        step: &StepContext<'_, B>,
        r: usize,
        meta: &RowMeta,
        _metas: &[RowMeta],
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let a = &config.attention;
        let n = config.n_embd;
        let hc = config.hyper_connection.count;
        let n_layer = config.n_layer;
        let eps = config.rms_eps;
        let hc_eps = config.hyper_connection.epsilon;
        let h = self.at(self.frame.residual);
        let h2 = self.at(self.frame.residual2);
        let pre_lag = self.at(self.frame.pre);
        let pre_a = self.at(self.frame.pre_a);
        let stream = step.stream;
        let slot = meta.slot;
        let pos = meta.pos;
        let embed_at = r as u64 * n as u64 * 4;

        // Residual streams start as the token embedding rounded to bf16.
        // SAFETY: the staged embedding row and `h` hold one row's values; the
        // row's buffers are sized by `Frame`.
        unsafe {
            self.ds4.embed_streams(
                stream,
                self.embed_dev.ptr().offset(embed_at),
                h,
                1,
                n as u32,
                hc as u32,
            )?;
            self.ds4.init_pre(stream, pre_lag, 1, hc as u32)?;
        }

        for layer in 0..n_layer {
            let lw = &self.layout.layers[layer];
            let ratio = a.compress_ratios[layer];
            // Engram on the layers that apply it.
            if let Some(ef) = &lw.engram {
                let e = config.engram.as_ref().expect("Engram layout with configuration");
                let row_bytes = engram::row_bytes(e)
                    .map_err(|x| ModelError::Invalid(format!("Engram row size: {x}")))?;
                let cols = e.cols();
                let layer_at = r as u64 * self.engram_row_bytes
                    + ef.layer_index as u64 * (cols * row_bytes) as u64;
                let staged =
                    self.engram_dev.as_ref().expect("Engram staging").ptr().offset(layer_at);
                let rows_out = self.at(self.frame.engram_rows);
                let kv_out = self.at(self.frame.engram_kv);
                // SAFETY: staged holds `cols` IQ4_NL rows of the layer, the
                // outputs have the sizes the Enram kernels read and write.
                unsafe {
                    self.ds4.engram_dequant(
                        stream,
                        staged,
                        rows_out,
                        cols as u32,
                        row_bytes as u32,
                        e.row_dim as u32,
                        GgmlType::IQ4_NL,
                    )?;
                    self.matvec(step, &ef.kv, rows_out, kv_out)?;
                    self.ds4.engram_gate(
                        stream,
                        h,
                        kv_out,
                        self.dense(ef.gate),
                        hc as u32,
                        n as u32,
                        1,
                        eps,
                    )?;
                }
            }

            // Attention half: mixes -> pre-norm -> attention -> hc_post.
            let mixes = self.at(self.frame.mixes);
            let post = self.at(self.frame.post);
            let comb = self.at(self.frame.comb);
            let x = self.at(self.frame.x);
            // SAFETY: the scratch buffers are sized by `Frame`, the weights
            // live in the arena, and the kernels run in stream order.
            unsafe {
                self.ds4.hc_mix(
                    stream,
                    h,
                    self.mat(&lw.hc_attn_fn),
                    config.wide() as u32,
                    (hc * (2 + hc)) as u32,
                    1,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_attn_scale),
                    self.dense(lw.hc_attn_base),
                    hc as u32,
                    config.hyper_connection.sinkhorn_iterations as u32,
                    hc_eps,
                    1,
                    pre_a,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h,
                    pre_lag,
                    self.dense(lw.attn_norm),
                    n as u32,
                    hc as u32,
                    1,
                    eps,
                    x,
                )?;
            }

            self.attention(step, r, layer, slot, pos, ratio, x)?;

            let attn_out = self.at(self.frame.attn_out);
            // SAFETY: as above: all scratch and weights are alive and sized.
            unsafe {
                self.ds4.hc_post(stream, attn_out, h, post, comb, n as u32, hc as u32, 1, h2)?;
                self.ds4.hc_mix(
                    stream,
                    h2,
                    self.mat(&lw.hc_ffn_fn),
                    config.wide() as u32,
                    (hc * (2 + hc)) as u32,
                    1,
                    eps,
                    mixes,
                )?;
                self.ds4.hc_split(
                    stream,
                    mixes,
                    self.dense(lw.hc_ffn_scale),
                    self.dense(lw.hc_ffn_base),
                    hc as u32,
                    config.hyper_connection.sinkhorn_iterations as u32,
                    hc_eps,
                    1,
                    pre_lag,
                    post,
                    comb,
                )?;
                self.ds4.hc_pre_norm(
                    stream,
                    h2,
                    pre_a,
                    self.dense(lw.ffn_norm),
                    n as u32,
                    hc as u32,
                    1,
                    eps,
                    x,
                )?;
            }

            self.moe(step, layer, x)?;

            let moe_out = self.at(self.frame.moe_out);
            // SAFETY: as above.
            unsafe {
                self.ds4.hc_post(stream, moe_out, h2, post, comb, n as u32, hc as u32, 1, h)?;
            }
        }

        // Final hyper-connection mix and output norm.
        let final_x = self.at(self.frame.x);
        // SAFETY: `pre_lag` holds the last layer's ffn pre gates; `final_x`
        // has room for one row of `n_embd` values.
        unsafe {
            self.ds4.hc_pre_norm(
                stream,
                h,
                pre_lag,
                self.dense(self.layout.output_norm),
                n as u32,
                hc as u32,
                1,
                eps,
                final_x,
            )?;
        }
        if let Some(ordinal) = meta.wanted {
            let logits =
                self.at(self.frame.logits).offset(u64::from(ordinal) * u64::from(n as u32) * 4);
            self.matvec(step, &self.layout.output, final_x, logits)?;
        }
        Ok(())
    }

    /// The attention of one layer for one row: the sliding window and the
    /// compressed cells of its source, selected by the indexer (all visible
    /// cells while at most `top_k` of them exist).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        step: &StepContext<'_, B>,
        r: usize,
        layer: usize,
        slot: u32,
        pos: u32,
        ratio: usize,
        x: DevicePtr,
    ) -> Result<(), ModelError> {
        let config = &self.config;
        let a = &config.attention;
        let lw = &self.layout.layers[layer];
        let stream = step.stream;
        let eps = config.rms_eps;
        let n = config.n_embd;
        let n_head = a.n_head;
        let head_dim = a.head_dim;
        let q_dim = n_head * head_dim;
        let qr = self.at(self.frame.qr);
        let qr_norm = self.at(self.frame.qr_norm);
        let q = self.at(self.frame.q);
        let kv = self.at(self.frame.kv);
        let o = self.at(self.frame.o);
        let joined = self.at(self.frame.joined);
        let attn_out = self.at(self.frame.attn_out);
        let rope = self.at(self.frame.rope);
        let pos_ptr = self.positions_dev.ptr().offset(r as u64 * 4);
        let rot_ptr = if ratio > 1 { self.rot_dev.ptr().offset(r as u64 * 4) } else { pos_ptr };

        // Queries: q_a -> q_a_norm -> q_b -> RoPE.
        self.matvec(step, &lw.q_a, x, qr)?;
        // SAFETY: qr holds one row of q_lora_rank values, qr_norm/q/rope are
        // scratch sized for one row.
        unsafe {
            self.ds4.finish_f32(
                stream,
                qr,
                1,
                a.q_lora_rank as u32,
                a.q_lora_rank as u64,
                Some(self.dense(lw.q_a_norm)),
                eps,
                0,
                1,
                None,
                false,
                0,
                false,
                Some(qr_norm),
                a.q_lora_rank as u64,
            )?;
        }
        self.matvec(step, &lw.q_b, qr_norm, q)?;
        self.rope_table(step, ratio > 0, pos_ptr, false)?;
        // SAFETY: q has 64 heads of 512 values; the rope table has one row.
        unsafe {
            self.ds4.finish_f32(
                stream,
                q,
                n_head as u32,
                head_dim as u32,
                head_dim as u64,
                None,
                eps,
                a.rope_dim as u32,
                n_head as u32,
                Some(rope),
                false,
                0,
                false,
                None,
                0,
            )?;
        }

        // Shared K/V: kv -> rms norm -> RoPE -> fp8 rounding.
        self.matvec(step, &lw.kv, x, kv)?;
        // SAFETY: as above; kv has one vector of head_dim values.
        unsafe {
            self.ds4.finish_f32(
                stream,
                kv,
                1,
                head_dim as u32,
                head_dim as u64,
                Some(self.dense(lw.kv_a_norm)),
                eps,
                a.rope_dim as u32,
                1,
                Some(rope),
                false,
                1,
                false,
                None,
                0,
            )?;
        }
        let window_cap = a.sliding_window as u32;
        let ring = pos % window_cap;
        // Store the raw window row into the layer's per-slot converted entry.
        // SAFETY: the window pool slot and table entry exist for `slot`; the
        // geometry is the same converted q8 geometry as the pages.
        unsafe {
            self.ds4.store_entry_rows(
                stream,
                kv,
                1,
                head_dim as u32,
                head_dim as u64,
                None,
                ring,
                0,
                self.window_tables.ptr(),
                slot,
                None,
                self.window_pool_base(layer),
                &self.geo,
            )?;
        }

        // Compressor of a source layer, and the indexer keys it owns.
        if ratio > 0 && a.is_kv_source(layer) {
            let comp = lw.compressor.as_ref().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: source layer has no compressor"))
            })?;
            let ck = self.at(self.frame.compress_kv);
            let cg = self.at(self.frame.compress_gate);
            let latent = self.at(self.frame.latent);
            let mut new_cell: Option<u32> = None;
            if ratio == 1 {
                self.matvec(step, &comp.kv, x, ck)?;
                // SAFETY: ck holds one row of head_dim values, latent receives
                // the normalized latent row; compressor weights are in the arena.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        DevicePtr::NULL,
                        self.dense(comp.norm),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        1,
                        i64::from(pos),
                        1,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos);
            } else if pos.is_multiple_of(2) {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                // SAFETY: both buffers hold one row of n_embd f32 values.
                unsafe {
                    stream.copy(pending, x, n * 4)?;
                }
            } else {
                let pending = self.pending_ptr(slot, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no pending buffer"))
                })?;
                self.matvec(step, &comp.kv, pending, ck)?;
                self.matvec(step, &comp.kv, x, ck.offset(head_dim as u64 * 4))?;
                let gate = comp.gate.as_ref().ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: ratio 2 compressor has no gate"))
                })?;
                self.matvec(step, gate, pending, cg)?;
                self.matvec(step, gate, x, cg.offset(head_dim as u64 * 4))?;
                let kv_state = self.at(self.frame.compress_kv_state);
                let gate_state = self.at(self.frame.compress_gate_state);
                // SAFETY: the two projected rows and state buffers hold ratio
                // (2) rows of head_dim values; latent receives one row.
                unsafe {
                    self.ds4.compress_pool(
                        stream,
                        ck,
                        cg,
                        self.dense(comp.norm),
                        kv_state,
                        gate_state,
                        2,
                        i64::from(pos - 1),
                        2,
                        head_dim as u32,
                        eps,
                        latent,
                    )?;
                }
                new_cell = Some(pos / 2);
            }
            if let Some(cell) = new_cell {
                let src_layer = a.kv_source_of[layer].unwrap_or(layer);
                if let Some(ix) = &lw.indexer
                    && let (Some(k_mat), Some(k_norm)) = (&ix.k, ix.k_norm)
                {
                    let k_idx = self.at(self.frame.k_idx);
                    self.matvec(step, k_mat, latent, k_idx)?;
                    self.rope_table(step, true, rot_ptr, true)?;
                    let key_pool = self.key_pool(step.pages, src_layer).ok_or_else(|| {
                        ModelError::Invalid(format!("layer {src_layer}: no key pool"))
                    })?;
                    // SAFETY: the key kernel reads one raw key row, the norm
                    // vector and the rotary table, and writes into the key pool
                    // slot the mirrored table names.
                    unsafe {
                        self.ds4.indexer_key_finish(
                            stream,
                            k_idx,
                            self.dense(k_norm),
                            rope,
                            self.key_tables.ptr(),
                            key_pool,
                            slot * self.table_stride,
                            cell,
                            1,
                            a.indexer.key_dim as u32,
                            a.rope_dim as u32,
                            eps,
                        )?;
                    }
                }
                self.rope_table(step, true, rot_ptr, false)?;
                // SAFETY: `latent` holds one normalized cell; the finishing
                // kernel rotates its last rope_dim values and rounds it to fp4.
                unsafe {
                    self.ds4.finish_f32(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        eps,
                        a.rope_dim as u32,
                        1,
                        Some(rope),
                        false,
                        2,
                        false,
                        None,
                        0,
                    )?;
                }
                let pool = self.source_pool(step.pages, layer).ok_or_else(|| {
                    ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
                })?;
                // SAFETY: the source's page table names a slot of the pool;
                // `cell` is a completed compressed cell of this sequence.
                unsafe {
                    self.ds4.store_entry_rows(
                        stream,
                        latent,
                        1,
                        head_dim as u32,
                        head_dim as u64,
                        None,
                        cell,
                        0,
                        step.tables,
                        slot * self.table_stride,
                        None,
                        pool,
                        &self.geo,
                    )?;
                }
            }
        }

        // Indexer query of an indexer source layer. TODO(phase4-runtime):
        // when the top-k range list is wired, score the keys with
        // `indexer_score` (and `candidate_max`/`candidate_blocks` at the
        // candidate source layer) and select cells with `select_cells`; while
        // every visible cell is selected, the selection is known without the
        // scores, so only the query and the keys are maintained here.
        if ratio > 0
            && a.is_indexer_source(layer)
            && let Some(ix) = &lw.indexer
        {
            let iq = self.at(self.frame.iq);
            self.matvec(step, &ix.q_b, qr_norm, iq)?;
            self.rope_table(step, true, pos_ptr, true)?;
            // SAFETY: qi is one row of indexer heads, the rope table one row.
            unsafe {
                self.ds4.indexer_query_finish(
                    stream,
                    iq,
                    rope,
                    iq,
                    1,
                    a.indexer.n_head as u32,
                    a.indexer.key_dim as u32,
                    a.rope_dim as u32,
                )?;
            }
        }

        // Attention over the window and the compressed cells of the source.
        let cells = (pos as usize + 1).checked_div(ratio).unwrap_or(0);
        let n_slots = if cells > 0 { 2 } else { 1 };
        let stage = self
            .row_stage_dev
            .ptr()
            .offset(((r * self.config.n_layer + layer) as u64) * LAYER_STAGE_BYTES as u64);
        let ranges = stage.offset(LAYER_RANGES_OFF as u64);
        let rows_ptr = stage.offset(LAYER_ROW_OFF as u64);
        let row_ids = stage.offset(LAYER_ROW_IDS_OFF as u64);
        let st_acc = self.at(self.frame.attn_acc);
        let st_lse = self.at(self.frame.attn_lse);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let window_item = stage.offset(LAYER_ITEMS_OFF as u64);
        // SAFETY: the staged item/range/row arrays for this row and layer name
        // the window pool slot and the scratch states.
        unsafe {
            self.ds4.sparse_attn(
                stream,
                &self.geo,
                window_item,
                ranges,
                rows_ptr,
                row_ids,
                1,
                self.window_tables.ptr(),
                DevicePtr::NULL,
                self.window_pool_base(layer),
                DevicePtr::NULL,
                DevicePtr::NULL,
                DevicePtr::NULL,
                q,
                st_acc,
                st_lse,
                scale,
            )?;
        }
        if n_slots == 2 {
            let pool = self.source_pool(step.pages, layer).ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: no compressed K/V pool"))
            })?;
            let compressed_item = stage.offset((LAYER_ITEMS_OFF + 48) as u64);
            // SAFETY: the compressed pool of `src_layer` and the step's page
            // table hold every visible cell of this row.
            unsafe {
                self.ds4.sparse_attn(
                    stream,
                    &self.geo,
                    compressed_item,
                    ranges,
                    rows_ptr,
                    row_ids,
                    1,
                    step.tables,
                    DevicePtr::NULL,
                    pool,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    q,
                    st_acc,
                    st_lse,
                    scale,
                )?;
            }
        }
        // SAFETY: the state slots and sinks are scratch/weights of the arena.
        unsafe {
            self.ds4.attn_merge(
                stream,
                rows_ptr,
                st_acc,
                st_lse,
                self.dense(lw.attn_sinks),
                1,
                n_head as u32,
                head_dim as u32,
                o,
            )?;
        }
        self.rope_table(step, ratio > 0, pos_ptr, false)?;
        // SAFETY: `o` holds 64 heads of 512 values; finish rotates inversely
        // and rounds to fp8.
        unsafe {
            self.ds4.finish_f32(
                stream,
                o,
                n_head as u32,
                head_dim as u32,
                head_dim as u64,
                None,
                eps,
                a.rope_dim as u32,
                n_head as u32,
                Some(rope),
                true,
                1,
                false,
                None,
                0,
            )?;
        }
        // Grouped output projection.
        let group_cols = q_dim / a.output_groups;
        let o_lora = a.output_lora_rank;
        let row_bytes = lw.output_a.row_bytes();
        for g in 0..a.output_groups {
            let input = o.offset(g as u64 * group_cols as u64 * 4);
            let output = joined.offset(g as u64 * o_lora as u64 * 4);
            let weight = self.mat(&lw.output_a).offset(g as u64 * o_lora as u64 * row_bytes);
            self.matvec_raw(
                step,
                lw.output_a.ty,
                weight,
                group_cols as u32,
                o_lora as u32,
                input,
                output,
            )?;
        }
        self.matvec(step, &lw.output_b, joined, attn_out)?;
        Ok(())
    }

    fn moe(&self, step: &StepContext<'_, B>, layer: usize, x: DevicePtr) -> Result<(), ModelError> {
        let config = &self.config;
        let lw = &self.layout.layers[layer];
        let shape = &lw.expert_shape;
        let n = config.n_embd;
        let ff = config.experts.ff;
        let stream = step.stream;
        let act = self.at(self.frame.act);
        let logits = self.at(self.frame.router_logits);
        let record = self.at(self.frame.route_record);
        let hidden = self.at(self.frame.expert_hidden);
        let out = self.at(self.frame.moe_out);
        let gate = self.at(self.frame.shared_gate);
        let up = self.at(self.frame.shared_up);
        let shared_out = self.at(self.frame.shared_out);
        let shared_act = self.at(self.frame.shared_act);
        // Routed experts add into the output, so it starts at zero.
        // SAFETY: `out` has room for one row of `n_embd` values.
        unsafe {
            stream.fill(out, 0, n * 4)?;
            step.kernels.quantize_activations(stream, x, act, n as u32, 1)?;
            let token = step.record.step().wrapping_add(1).max(1);
            self.experts.route_sqrt_softplus(
                stream,
                shape,
                self.mat(&lw.router),
                act,
                logits,
                self.dense(lw.router_bias),
                self.slot_table.ptr(),
                record,
                1,
                token,
                config.experts.weights_scale,
            )?;
            self.experts.experts_clamped(
                stream,
                shape,
                self.weights.expert_pool(lw),
                self.slot_table.ptr(),
                None,
                record,
                act,
                hidden,
                out,
                None,
                1,
                None,
                config.swiglu_clamp_exp[layer],
            )?;
        }
        // Shared expert with the layer's clamp, added without a scalar gate.
        self.matvec(step, &lw.shared_gate, x, gate)?;
        self.matvec(step, &lw.shared_up, x, up)?;
        // SAFETY: gate/up hold one row of `ff`, shared_act has the prepared
        // layout for `ff`, and shared_down reads it.
        unsafe {
            self.ds4.swiglu_clamp_quant(
                stream,
                gate,
                up,
                config.swiglu_clamp_shexp[layer],
                shared_act,
                ff as u32,
            )?;
            step.kernels.matvec(
                stream,
                lw.shared_down.ty,
                self.mat(&lw.shared_down),
                shared_act,
                shared_out,
                ff as u32,
                n as u32,
                1,
            )?;
            step.kernels.add_f32(stream, out, shared_out, n as u32)?;
        }
        Ok(())
    }
}
