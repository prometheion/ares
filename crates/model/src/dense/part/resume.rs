//! What a part does for the prefix cache, on the shared slot arena and its
//! checkpoints (`blocks/slots.rs`): what it declares, its checkpoint, the
//! copies the step record carries (saves, restores, copies of pages), the
//! transfers of the level on SSD, and the rows of a replay.
//!
//! **A checkpoint** of a part is what a sequence resumes from on this device:
//! its slot of the arena (the convolution windows and delta-rule matrices of
//! its blocks) and, on the device that holds the MTP block, the block's
//! carry (the final hidden state of the sequence's last row, which the
//! block's keys and values of the next row are computed from).
//!
//! **A page** is copied whole, for every attention block (its K and V, and its
//! indexer's pooled keys where it has one) and for the draft block's own array,
//! because the cells of an entry lie in planes per head; cells past those the
//! sequence has are not read before it writes them. A sequence's indexer carry
//! is in its slot of the arena, so in its checkpoints.
//!
//! **A replay** appends nothing to the shared pages: its rows read the cells
//! that are cached already and only advance the recurrent state. The
//! sliding-window rings are written by replay rows like any other rows, so a
//! resumed prefix rebuilds them. A save settles them first (`blocks/rings.rs`),
//! so that the entries of a checkpoint are those of its position.

use ares_gpu::{DeviceBuffer as _, DevicePtr, Gpu, StateFormat};
use ares_runtime::{DeviceTransfer, InnerSave, ModelError, RecordView, TransferKind};

use super::{MTP_KV, Options, Part, geometry, invalid};
use crate::blocks::recurrent;
use crate::blocks::slots::{
    self, CopyCounts, Declared, GroupDecl, PageArray, PageGroup, Pages, Places, SlotLayout,
};
use crate::dense::DenseArchitecture;
use crate::dense::Shape;
use crate::dense::placement::Placement;

/// The bytes of one sequence's state on device `index` of `placement`: the
/// recurrent state of its recurrent blocks, and the carry of the indexer of its
/// attention blocks that have one.
pub fn state_slot_bytes(c: &Shape, placement: &Placement, index: usize, state: StateFormat) -> u64 {
    let r = &c.recurrent;
    let mut slot = SlotLayout::new();
    for (layer, slice) in placement.devices[index].blocks.iter().enumerate() {
        let Some(slice) = slice.as_ref().filter(|s| !s.heads.is_empty()) else {
            continue;
        };
        if c.is_attention(layer) {
            if let Some(indexer) = c.indexer(layer) {
                slot.take(indexer.carry_bytes(c.attention.rope.dim));
            }
            continue;
        }
        let n_k = slice.heads.len() as u32;
        let shape = ares_cuda::RecurrentShape {
            n_k_heads: n_k,
            n_v_heads: n_k * (r.n_v_heads / r.n_k_heads) as u32,
            head_dim: r.head_k_dim as u32,
            conv_kernel: r.conv_kernel as u32,
        };
        recurrent::place(&shape, state, &mut slot);
    }
    slot.bytes()
}

/// The bytes of one checkpoint on device `index`: its state, its sliding-window
/// rings, and where the MTP block is, the block's carry: the last row of the
/// residual (all its streams) and the block's indexer carry where its attention
/// has an indexer.
pub fn checkpoint_bytes(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> u64 {
    let carry = placement.mtp().filter(|draft| draft.device == index).map_or(0, |_| {
        c.wide() as u64 * 4
            + c.attention_indexer().map_or(0, |ix| ix.carry_bytes(c.attention.rope.dim))
    });
    state_slot_bytes(c, placement, index, opts.state)
        + super::ring_bytes(c, placement, index, opts)
        + carry
}

/// Whether the rings of its sliding layers are all that a model keeps of a sequence besides the
/// pages, on every device of `placement`: then a checkpoint at any position inside a step can be
/// taken after it ([`Part::save_inside`]).
pub(crate) fn rings_alone(c: &Shape, placement: &Placement, opts: &Options) -> bool {
    let rings = |d| super::ring_bytes(c, placement, d, opts);
    (0..placement.n_devices()).all(|d| checkpoint_bytes(c, placement, d, opts) == rings(d))
        && (0..placement.n_devices()).any(|d| rings(d) > 0)
}

/// What device `index` of `placement` keeps of a sequence and of a page, for
/// the prefix cache: its checkpoint, the K/V group of its attention blocks
/// (every K/V entry the device holds of a page) and, where it is, the draft
/// block's group.
pub(crate) fn declared(c: &Shape, placement: &Placement, index: usize, opts: &Options) -> Declared {
    let attention = placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(layer, slice)| {
            let slice = slice.as_ref()?;
            (c.is_attention(layer) && !slice.heads.is_empty() && !c.ringed(layer, opts.max_rows))
                .then(|| geometry(c, opts.kv, slice.heads.len() as u32))
        })
        .collect();
    let mut groups = vec![GroupDecl { formats: opts.kv, layers: attention }];
    // The MTP block's formats decide when a page has its final form on
    // every device, wherever the block is.
    if let Some(draft) = placement.mtp() {
        let layers = match draft.device == index {
            true => vec![geometry(c, MTP_KV, c.attention.n_head_kv as u32)],
            false => Vec::new(),
        };
        groups.push(GroupDecl { formats: MTP_KV, layers });
    }
    // The pooled keys of the attention blocks with an indexer: an array per block, a slot per
    // page.
    let arrays = placement.devices[index]
        .blocks
        .iter()
        .enumerate()
        .filter(|(layer, slice)| {
            slice.as_ref().is_some_and(|s| c.is_attention(*layer) && !s.heads.is_empty())
        })
        .filter_map(|(layer, _)| c.indexer(layer))
        .map(|ix| ix.page_bytes())
        .sum::<u64>()
        // The pooled keys of the MTP block's indexer, where the block has one.
        + placement
            .mtp()
            .filter(|draft| draft.device == index)
            .and_then(|_| c.attention_indexer())
            .map_or(0, |ix| ix.page_bytes());
    Declared { checkpoint: checkpoint_bytes(c, placement, index, opts), groups, arrays }
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    /// The bytes of one checkpoint of this part.
    pub fn checkpoint_bytes(&self) -> u64 {
        self.places.bytes()
    }

    /// Bytes of page-locked host memory the part's checkpoint places hold now.
    pub fn checkpoint_ram(&self) -> u64 {
        self.places.locked()
    }

    /// The requests whose places found no room in the RAM limit.
    pub fn take_refused(&mut self, out: &mut Vec<ares_runtime::SequenceFault>) {
        self.places.take_refused(out);
    }

    /// Copies the checkpoint state of `slot` into `place` on the host: the
    /// slot's recurrent state and the MTP block's carry row of the slot.
    /// Queued on `stream`; the place is not read before the stream has passed.
    pub fn save_state(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        place: u32,
    ) -> Result<(), ModelError> {
        self.state.check(slot)?;
        // The rings are saved as they are at the sequence's position.
        let status = self.at(self.s.status);
        if let (Some(rings), Some(pool)) = (&mut self.ring_kv, &self.ring_pool) {
            rings.settle_rings(self.attention.as_ref(), stream, slot, pool.ptr(), status)?;
        }
        self.places.save(stream, &self.checkpoint, slot, place, &[])
    }

    /// Locks the places of the checkpoints a step saves inside its rows, where a step's saves
    /// lock theirs: not behind the step's kernels.
    pub fn hold_places(&mut self, saves: &[InnerSave]) -> Result<(), ModelError> {
        saves.iter().try_for_each(|save| self.places.hold(save.slot, save.place))
    }

    /// Queues checkpoints at positions inside the rows of the step just enqueued, behind it:
    /// for a part whose only state of a sequence is its sliding-window rings, which still hold
    /// the window of every such position (`rings_alone`).
    pub fn save_inside(
        &mut self,
        stream: &B::Stream,
        saves: &[InnerSave],
    ) -> Result<(), ModelError> {
        if saves.is_empty() {
            return Ok(());
        }
        if self.checkpoint.bytes() != self.ring_bytes_per_slot() {
            return Err(invalid("a checkpoint inside a step holds sliding-window rings alone"));
        }
        // A device that holds global layers alone keeps nothing of a sequence.
        let (Some(rings), Some(pool)) = (&mut self.ring_kv, &self.ring_pool) else {
            return Ok(());
        };
        let status = self.scratch.ptr().offset(self.s.status);
        let points: Vec<(u32, u32)> = saves.iter().map(|s| (s.slot, s.position)).collect();
        let (places, checkpoint) = (&mut self.places, &self.checkpoint);
        let kernels = self.attention.as_ref();
        rings.settle_rings_inside(kernels, stream, pool.ptr(), status, &points, |i| {
            places.save(stream, checkpoint, saves[i].slot, saves[i].place, &[])
        })
    }

    /// Copies `place` into the slot: the opposite of [`Part::save_state`].
    pub fn restore_state(
        &mut self,
        stream: &B::Stream,
        slot: u32,
        place: u32,
    ) -> Result<(), ModelError> {
        self.state.check(slot)?;
        if let Some(rings) = &mut self.ring_kv {
            rings.restored_ring(slot);
        }
        self.places.restore(stream, &self.checkpoint, slot, place, &mut [])
    }

    /// Everything the part keeps per page: the K/V group of the attention
    /// blocks and the MTP block's, both in the engine's pool of pages, and the
    /// pooled keys of the blocks with an indexer, an array per block.
    fn pages(&mut self, pages: DevicePtr) -> Result<Pages<'_, B>, ModelError> {
        let mut arrays = self.page_arrays(pages);
        // A draft block of the model's kind keeps its pooled keys in the same pages.
        arrays.extend(
            self.mtp
                .as_ref()
                .and_then(|m| m.block())
                .map_or_else(Vec::new, |b| b.page_arrays(pages)),
        );
        // Without an attention layer (a few recurrent layers of a split) a page holds nothing here.
        let Some(kernels) = self.attention.as_ref() else {
            return Ok(Pages { groups: Vec::new(), arrays, count: self.n_pages });
        };
        let status = self.scratch.ptr().offset(self.s.status);
        let mut groups =
            vec![PageGroup { group: &mut self.kv, pages, kernels, status, lags: false }];
        if let Some(m) = &mut self.mtp {
            let group = match &mut m.layer {
                super::mtp::Draft::Layer(layer) => &mut layer.kv,
                super::mtp::Draft::Block(block) => &mut block.kv,
            };
            groups.push(PageGroup { group, pages, kernels, status, lags: false });
        }
        Ok(Pages { groups, arrays, count: self.n_pages })
    }

    /// The pooled keys of the attention blocks with an indexer in the pages at `pages`: an
    /// array per block, a slot per page.
    fn page_arrays(&self, pages: DevicePtr) -> Vec<PageArray> {
        let Some(ix) = &self.indexer else { return Vec::new() };
        let bytes = ix.indexer.key_slot_bytes();
        self.attention_at
            .iter()
            .flatten()
            .filter_map(|at| at.index)
            .map(|at| PageArray { base: pages.offset(at.key_pool), bytes })
            .collect()
    }

    /// Carries out this part's share of a transfer of the prefix cache's level
    /// on SSD (`ares_runtime::DeviceModel::transfer`): a page's K/V entries of
    /// every attention block and of the MTP block, in the form they have,
    /// or a checkpoint place. Runs between steps; the caller waits for the
    /// stream.
    pub fn transfer(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        match item.kind {
            TransferKind::PageOut | TransferKind::PageIn | TransferKind::PageMove { .. } => {
                if item.object >= self.n_pages {
                    return Err(invalid(format!(
                        "page {} of {} in a transfer",
                        item.object, self.n_pages
                    )));
                }
                self.pages(pages)?.transfer(stream, item)
            }
            TransferKind::StateOut | TransferKind::StateIn => self.places.transfer(item),
        }
    }

    /// Copies page `from` into page `to`, in every attention block and in the
    /// MTP block: the converted entry, or, where the formats have a tile
    /// mean, the exact entry (`Group::copy_page` of `blocks/kv.rs`).
    pub fn copy_page(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        if from >= self.n_pages || to >= self.n_pages || from == to {
            return Err(invalid(format!(
                "page copy from {from} to {to} among {} pages",
                self.n_pages
            )));
        }
        self.pages(pages)?.copy(stream, from, to)
    }

    /// Enqueues the copies of a step record in the order the record's
    /// documentation gives, after the commit of the step before: the saves,
    /// the page copies, the restores. Also settles the timing of the copies of
    /// the step that ran last.
    pub fn enqueue_copies(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        record: &RecordView<'_>,
    ) -> Result<(), ModelError> {
        slots::enqueue_copies(self, stream, pages, record)
    }
}

impl<B: Gpu, A: DenseArchitecture> slots::Copies<B> for Part<B, A> {
    fn places(&mut self) -> &mut Places<B> {
        &mut self.places
    }

    fn save(&mut self, stream: &B::Stream, slot: u32, place: u32) -> Result<(), ModelError> {
        self.save_state(stream, slot, place)
    }

    fn restore(&mut self, stream: &B::Stream, slot: u32, place: u32) -> Result<(), ModelError> {
        self.restore_state(stream, slot, place)
    }

    fn copy(
        &mut self,
        stream: &B::Stream,
        pages: DevicePtr,
        from: u32,
        to: u32,
    ) -> Result<(), ModelError> {
        self.copy_page(stream, pages, from, to)
    }

    fn copied(&mut self, counts: CopyCounts, ms: [f64; 3]) {
        if let Some(profile) = &self.opts.profile {
            profile.add_copies(self.index, counts, ms);
        }
    }
}
