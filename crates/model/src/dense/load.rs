//! The weights of one device: which bytes of the model file it holds and
//! where they are in its arena.
//!
//! All weights of a device live in one allocation (the driver rounds every
//! allocation up, and a model has hundreds of tensors). A device that holds a
//! slice of a matrix gets the rows or the columns of its slice, gathered at
//! load into a matrix of the same type: the same bytes per value, never
//! decoded.
//!
//! A matrix lies in the arena in one of two layouts ([`Mat::layout`]): as the
//! file stores it, or in its device layout, the same bytes rearranged for the
//! tensor cores with the rows rounded up to 16. Which one is chosen per matrix
//! by timing both on the device (`choose.rs`). A matrix that something else
//! than a product reads keeps the file's layout: the rows of the embedding
//! table that the draft chain's gather decodes (see `blocks/rows.rs`: the rest of
//! the table lies in host memory) and a head whose rows they are. A slice is cut
//! in the file's layout and then rearranged, because the device layout mixes
//! 16 rows; for the same reason a head whose first rows the MTP block reads
//! as a matrix of their own is laid out in two parts when a part takes the
//! device layout ([`HeadW`]).
//!
//! The bytes are read from the model file with ordinary reads and uploaded
//! from the loader's memory (`blocks/arena.rs`); a matrix in its device layout
//! is uploaded in the file's to a place that is free for the moment and
//! rearranged by a kernel into its own.

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::Ledger;
use ares_gpu::WeightPtr;
use ares_gpu::{Arena as DeviceArena, Device as _, Kernels as _, Stream as _};
use ares_gpu::{Cuda, DevicePtr, EmbedRows, Gangs, Gpu, KeptRows, Precision, WeightLayout};
use ares_runtime::ModelError;

use super::choose::{Balance, Chooser, LayoutReport, Layouts, MatrixShape, Prep, Usage};
use super::placement::{BlockSlice, DevicePlan, DraftPlan};
pub(crate) use crate::blocks::arena::read_matrix;
use crate::blocks::arena::{self, ALIGN, Ranges, Reader, Source, columns_in, gather};
use crate::blocks::head::runs_of;
use crate::blocks::rows::TableShape;
use crate::files::Matrix;
use crate::lora::LoraSet;
use crate::pipeline::Shape;
use crate::pipeline::shape::QueryNorm;
use crate::pipeline::tensors::{
    AttentionTensors, Columns, DraftBlock, GateTensors, InboundTensors, MixerTensors, MtpTensors,
    StreamMixerTensors, Tensors,
};
use crate::pipeline::weights::{self, Arena, Item, LoraEmbed, LoraGroup};

pub(crate) use crate::pipeline::weights::{
    AttentionW, GateW, IndexerW, Mat, MixerW, ProjectionW, RecurrentW, StreamMixerW,
};

#[derive(Clone, Debug)]
pub(crate) struct FfnW {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

/// A device's slice of a block.
#[derive(Clone, Debug)]
pub(crate) struct BlockW {
    /// The block's index in the model.
    pub layer: usize,
    pub attn_norm: u64,
    pub post_norm: u64,
    /// The norm after the mixer, before the residual add (`None`: none).
    pub attn_post_norm: Option<u64>,
    /// The norm after the feed-forward part, before the residual add (`None`: none).
    pub ffn_post_norm: Option<u64>,
    pub mixer: MixerW,
    /// `None` when the device holds no row of the feed-forward part.
    pub ffn: Option<FfnW>,
}

/// The stream mixers of a model of several residual streams on a device: two per block of
/// [`DeviceWeights::blocks`] (in front of its mixer and of its feed-forward part) and the one in
/// front of the head, where the device holds the head.
#[derive(Clone, Debug, Default)]
pub(crate) struct StreamsW {
    pub blocks: Vec<[StreamMixerW; 2]>,
    pub head: Option<StreamMixerW>,
}

/// The input of a part of one layer that is a draft block of the model's own kind
/// (`dense::InboundTensors`): offsets of the norms' weights and the two projections.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InboundW {
    pub norm_embedding: u64,
    pub norm_hidden: u64,
    pub fc_embedding: Mat,
    pub fc_hidden: Mat,
}

/// The model's MTP block (its next-token-prediction block) on the device
/// that holds it, whole.
#[derive(Clone, Debug)]
pub(crate) struct MtpW {
    /// The projection of the embedding and the hidden state, as the two
    /// matrices its columns make: `x = proj_e e' + proj_h h'`.
    pub proj_e: Mat,
    pub proj_h: Mat,
    /// Offsets of the norm weights of the embedding, the hidden state and the
    /// block's output.
    pub enorm: u64,
    pub hnorm: u64,
    pub head_norm: u64,
    /// The block itself: an attention block with all its heads.
    pub block: BlockW,
    /// The draft head: the first rows of the output head on this device.
    pub head: Mat,
}

/// The arena being laid out (`pipeline/weights.rs`), with the chooser of the layouts.
struct Layout<'g, 'c, B: Gpu> {
    arena: Arena<'g>,
    chooser: Chooser<'c, B>,
    /// What the matrices of the model's blocks are used for.
    model: Usage,
    /// How the norm in front of a half block is prepared for its products.
    normed: Prep,
}

impl<'g, B: Gpu> Layout<'g, '_, B> {
    fn push(&mut self, source: Source<'g>) -> u64 {
        self.arena.push(source)
    }

    fn floats(&mut self, values: &[f32]) -> u64 {
        self.arena.floats(values)
    }

    /// The layouts for matrices of `shapes` that read the same input; `half`
    /// is the half block of the model they belong to, if any (the mixer of
    /// block 0 is half 0).
    fn choose(
        &mut self,
        shapes: &[MatrixShape],
        usage: Usage,
        prep: Prep,
        half: Option<u32>,
    ) -> Result<Vec<WeightLayout>, ModelError> {
        self.chooser.group(shapes, usage, prep, half)
    }

    /// A matrix that keeps the file's layout: something else than a product
    /// reads it.
    fn kept(&mut self, m: &Matrix<'g>, rows: Vec<Range<usize>>) -> Mat {
        self.rows(m, rows, WeightLayout::File)
    }

    /// Rows `rows` of `m` (range after range) as a matrix of its own.
    fn rows(&mut self, m: &Matrix<'g>, rows: Vec<Range<usize>>, layout: WeightLayout) -> Mat {
        let (ty, n_out, n_in) = rows_shape(m, &rows);
        self.chooser.placed(ty, layout, n_out, n_in);
        self.arena.rows(m, rows, layout)
    }

    /// Columns `columns` of every row of `m` (range after range, whole blocks
    /// of the matrix's type: [`columns_shape`] checks it) as a matrix of its
    /// own.
    fn columns(&mut self, m: &Matrix<'g>, columns: Vec<Range<usize>>, layout: WeightLayout) -> Mat {
        let n_in = columns.iter().map(|r| r.len()).sum::<usize>() as u32;
        self.chooser.placed(m.ty(), layout, m.rows() as u32, n_in);
        self.arena.columns(m, columns, layout)
    }
}

/// The shape of the token embedding table `m`.
pub(super) fn table_shape(m: &Matrix<'_>) -> TableShape {
    TableShape { ty: m.ty(), n_vocab: m.rows() as u32, n_embd: m.cols() as u32 }
}

/// One range as a list of ranges.
fn one(range: Range<usize>) -> Vec<Range<usize>> {
    std::iter::once(range).collect()
}

/// The shape of rows `rows` of `m` as a matrix of their own.
fn rows_shape(m: &Matrix<'_>, rows: &[Range<usize>]) -> MatrixShape {
    weights::rows_shape(m, rows)
}

/// The shape of columns `columns` of `m` as a matrix of their own; they must
/// be whole blocks of the matrix's type.
fn columns_shape(m: &Matrix<'_>, columns: &[Range<usize>]) -> Result<MatrixShape, ModelError> {
    Ok((m.ty(), m.rows() as u32, columns_in(m, columns)?))
}

/// The value-head ranges that belong to key heads `keys`, each head
/// `per_head` items wide.
fn value_ranges(c: &Shape, keys: &Range<u32>, per_head: usize) -> Vec<Range<usize>> {
    let r = &c.recurrent;
    let keys = keys.start as usize..keys.end as usize;
    arena::value_ranges(r.n_k_heads, r.n_v_heads, &keys, per_head)
}

/// The rows of the output head on a device.
#[derive(Clone, Debug)]
pub(crate) struct HeadW {
    /// The rows as matrices, in order: one, or two when the MTP block
    /// reads the first rows as a matrix of their own and a part lies in its
    /// device layout, of which a product cannot read the first rows alone:
    /// the draft head, then the rest.
    pub parts: Vec<Mat>,
    /// All rows.
    pub n_out: u32,
    /// The token of the first row.
    pub first_token: u32,
}

/// What a load needs to know of the model's options: how the layouts are
/// chosen and which rows the products will run with.
#[derive(Clone, Debug)]
pub(crate) struct LoadOptions {
    pub layouts: Layouts,
    /// The LoRA adapters whose pairs go into each device's arena.
    pub lora: Option<Arc<LoraSet>>,
    pub precision: Precision,
    /// The rows of the products of a decode step of the model's blocks.
    pub decode_rows: u32,
    /// The rows prompts are read in at a time.
    pub prompt_rows: u32,
    /// The most rows of a step, for which the scratch is laid out.
    pub step_rows: u32,
    /// Which products the kernels take that decode a weight once a launch.
    pub gangs: Gangs,
    /// Whether the norm in front of each half block is written by the merge
    /// of a tensor split, in the forms the half's products read.
    pub merged: bool,
}

/// The token embedding on the device that embeds the step's tokens or holds
/// the MTP block: the table's shape, and the rows of it that lie on the
/// device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbedW {
    pub table: TableShape,
    /// The rows the draft chain can pick; none without an MTP block here.
    pub kept: Option<KeptW>,
    /// Whether the device embeds the step's tokens.
    pub embeds: bool,
}

/// The rows of the embedding table that lie on a device: the rows of the
/// draft head, for the tokens the chain picks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KeptW {
    /// The rows, in the file's layout: the draft head's, in its order.
    pub rows: Mat,
    /// The tokens of the rows (u32 each, ascending): the offset of the list
    /// in the arena. `None`: the rows are those of the first tokens.
    pub tokens: Option<u64>,
    /// Whether the rows are the first rows of the head, which a tied model
    /// holds anyway.
    pub shared_with_head: bool,
}

impl EmbedW {
    /// Whether the host stages rows for the gather: the device keeps rows
    /// for fewer than all tokens.
    pub fn stages(&self) -> bool {
        self.kept.is_none_or(|k| k.rows.n_out < self.table.n_vocab)
    }
}

/// The tables of a device's tensors: where each is in the arena.
#[derive(Debug)]
struct Tables {
    blocks: Vec<BlockW>,
    embedding: Option<EmbedW>,
    output_norm: u64,
    head: Option<HeadW>,
    head_tokens: Option<u64>,
    mtp: Option<MtpW>,
    draft_head: Option<Mat>,
    inbound: Option<InboundW>,
}

/// The weights of one device.
#[derive(Debug)]
pub(crate) struct DeviceWeights<B: Gpu = Cuda> {
    /// The arena, in as many buffers as the device's largest buffer asks for, cut where tensors
    /// begin (#257).
    arena: DeviceArena<B>,
    pub blocks: Vec<BlockW>,
    /// The token embedding, on the device that embeds the step's tokens.
    pub embedding: Option<EmbedW>,
    pub output_norm: u64,
    /// The rows of the output head on this device.
    pub head: Option<HeadW>,
    /// The tokens of those rows (u32 each) when a draft vocabulary reorders
    /// the head: the offset of the list in the arena.
    pub head_tokens: Option<u64>,
    /// The MTP block, on the device that holds it.
    pub mtp: Option<MtpW>,
    /// The draft head (the first rows of the output head here), on the device
    /// of the draft plan, for the MTP block or a drafter from a file.
    pub draft_head: Option<Mat>,
    /// The stream mixers of a model of several residual streams.
    pub streams: Option<StreamsW>,
    /// What a part of one layer reads its rows from in place of the embedding: the input of
    /// a draft block of the model's own kind (`part/block.rs`).
    pub inbound: Option<InboundW>,
    /// How long the upload took, the rearranging of the matrices in their
    /// device layout included.
    pub upload: Duration,
    /// The LoRA entries of each matrix, indexed by `Mat::lora`.
    pub lora_groups: Vec<LoraGroup>,
    /// The embedding table's LoRA pairs.
    pub lora_embed: Vec<LoraEmbed>,
    /// Which `(adapter, tensor)` pairs this device bound.
    pub lora_bound: Vec<(u32, String)>,
    /// Number of adapters the model was loaded with.
    pub lora_adapters: u32,
    /// Which matrices got which layout, and what choosing took.
    pub layouts: LayoutReport,
}

impl<B: Gpu> DeviceWeights<B> {
    /// The device address of offset `at` of the arena.
    pub fn at(&self, at: u64) -> DevicePtr {
        self.arena.ptr(at)
    }

    /// A matrix as the products take it: its address and its factor.
    pub fn mat(&self, m: &Mat) -> WeightPtr {
        WeightPtr { at: self.at(m.at), factor: m.factor }
    }

    /// The bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.arena.len()
    }

    /// Where the embedding gather finds its rows: the rows this device keeps
    /// and the rows staged at `staged` (null for none). `None` on a device
    /// that does not embed.
    pub fn embed_rows(&self, staged: DevicePtr) -> Option<EmbedRows> {
        let EmbedW { table, kept, .. } = self.embedding?;
        let kept = kept.map_or(KeptRows::NONE, |k| KeptRows {
            rows: self.at(k.rows.at),
            tokens: k.tokens.map_or(DevicePtr::NULL, |at| self.at(at)),
            count: k.rows.n_out,
        });
        Some(EmbedRows { ty: table.ty, n_vocab: table.n_vocab, n_embd: table.n_embd, kept, staged })
    }

    /// Lays out and uploads what `plan` gives device `index`; `draft` is the
    /// placement's MTP block, whose device holds it and whose order of the
    /// head's rows every device follows. The ledger's entry starts
    /// with `name`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: &B::Device,
        kernels: &B::Kernels,
        layers: &B::LayerKernels,
        ledger: &mut Ledger,
        name: &str,
        c: &Shape,
        w: &Tensors<'_>,
        plan: &DevicePlan,
        draft: Option<&DraftPlan>,
        index: usize,
        opts: LoadOptions,
        balance: Option<&Balance>,
    ) -> Result<Self, ModelError> {
        let laid = lay_out::<B>(device, kernels, layers, c, w, plan, draft, index, opts, balance)?;
        Self::upload(device, kernels, ledger, name, laid, device.max_buffer_bytes())
    }

    /// Uploads what [`lay_out`] laid out into an arena of buffers of at most `limit` bytes.
    fn upload(
        device: &B::Device,
        kernels: &B::Kernels,
        ledger: &mut Ledger,
        name: &str,
        laid: Laid<'_>,
        limit: u64,
    ) -> Result<Self, ModelError> {
        let Laid {
            items,
            len,
            tables,
            layouts,
            streams,
            lora_groups,
            lora_embed,
            lora_bound,
            lora_adapters,
        } = laid;
        let Tables { blocks, embedding, output_norm, head, head_tokens, mtp, draft_head, inbound } =
            tables;

        let bytes = len.next_multiple_of(ALIGN).max(ALIGN);
        ledger.reserve(format!("{name} weights"), bytes)?;
        let starts: Vec<u64> = items.iter().map(|item| item.at).collect();
        let arena = DeviceArena::<B>::with_limit(device, bytes, &starts, limit)?;
        let begun = Instant::now();
        // A matrix in its device layout is uploaded in the file's and
        // rearranged by a kernel, so its file form needs a place for a
        // moment: the end of the arena, which the tensors written later
        // overwrite, or for the last matrices, which reach into that end
        // themselves or whose file form would lie across two of the arena's
        // buffers, a scratch buffer of their size.
        let tail_of = |item: &Item<'_>| {
            let at = bytes.checked_sub(item.source.len())? / ALIGN * ALIGN;
            arena.slice(at, item.source.len()).ok()?;
            let end = item.at
                + B::Kernels::layout_bytes(
                    item.rearrange?.0,
                    WeightLayout::Device,
                    item.rearrange?.1,
                    item.rearrange?.2,
                )?;
            (at >= end).then_some(at)
        };
        let scratch_bytes = items
            .iter()
            .filter(|item| item.rearrange.is_some() && tail_of(item).is_none())
            .map(|item| item.source.len())
            .max();
        let scratch =
            scratch_bytes.map(|b| DeviceArena::<B>::new(device, b.max(ALIGN), &[])).transpose()?;
        let stream = B::Stream::new(device)?;
        let mut reader = Reader::new();
        for item in &items {
            let Some((ty, n_out, n_in)) = item.rearrange else {
                item.source.write(&arena, item.at, &mut reader)?;
                continue;
            };
            let from = match (tail_of(item), &scratch) {
                (Some(at), _) => {
                    item.source.write(&arena, at, &mut reader)?;
                    arena.ptr(at)
                }
                (None, Some(scratch)) => {
                    item.source.write(scratch, 0, &mut reader)?;
                    scratch.ptr(0)
                }
                (None, None) => unreachable!("the scratch was sized for this matrix"),
            };
            // SAFETY: `from` holds the matrix in the file's layout (the write
            // above has reached the device) and the arena at `item.at` has
            // the bytes of its device layout, which do not overlap `from`;
            // both are aligned to `ALIGN`.
            unsafe {
                kernels.rearrange(&stream, ty, from, arena.ptr(item.at), n_out, n_in)?;
            }
            // The place of the file form is written again by the next tensor.
            stream.synchronize()?;
        }
        Ok(Self {
            arena,
            blocks,
            embedding,
            output_norm,
            head,
            head_tokens,
            mtp,
            draft_head,
            streams,
            inbound,
            upload: begun.elapsed(),
            layouts,
            lora_groups,
            lora_embed,
            lora_bound,
            lora_adapters,
        })
    }
}

/// A device's arena laid out and not yet uploaded: its tensors in order, its
/// length, the tables of where each is, and the layouts the chooser took.
struct Laid<'g> {
    items: Vec<Item<'g>>,
    len: u64,
    tables: Tables,
    layouts: LayoutReport,
    /// The stream mixers, apart from the tables (whose digest a test holds for one stream).
    streams: Option<StreamsW>,
    lora_groups: Vec<LoraGroup>,
    lora_embed: Vec<LoraEmbed>,
    lora_bound: Vec<(u32, String)>,
    lora_adapters: u32,
}

/// Lays out the arena of what `plan` gives device `index` ([`DeviceWeights::load`]).
#[allow(clippy::too_many_arguments)]
fn lay_out<'g, B: Gpu>(
    device: &B::Device,
    kernels: &B::Kernels,
    layers: &B::LayerKernels,
    c: &Shape,
    w: &Tensors<'g>,
    plan: &DevicePlan,
    draft: Option<&DraftPlan>,
    index: usize,
    opts: LoadOptions,
    balance: Option<&Balance>,
) -> Result<Laid<'g>, ModelError> {
    let rows = (opts.prompt_rows, opts.step_rows);
    let chooser =
        Chooser::<B>::new(device, kernels, layers, opts.layouts, opts.precision, rows, opts.gangs);
    let model = Usage { decode_rows: opts.decode_rows.max(1), prompt: true };
    let normed = if opts.merged { Prep::Merge } else { Prep::Launch };
    // The tensors are laid out twice: once for the chooser to see every
    // matrix and what the weights take in all, and, when it has probed
    // and decided, once more with the layouts it chose.
    // The adapters' values are not built in this pass, only their room counted, and nothing of
    // the pass is kept past the chooser's decision but the ranges and the length.
    let arena = Arena { ranges: Some(Ranges::default()), ..Arena::sizing(opts.lora.clone()) };
    let mut layout = Layout { arena, chooser, model, normed };
    let (sizing_tables, _) = tables(&mut layout, c, w, plan, draft, index)?;
    if sizing_tables.embedding.is_some() {
        layout.arena.lora_embedding();
    }
    let Layout { arena, mut chooser, .. } = layout;
    let Arena { items, len: sizing_len, ranges, .. } = arena;
    drop(items);
    chooser.decide(sizing_len, balance.map(|b| (b, index)))?;
    let arena = Arena { ranges, ..Arena::with_lora(opts.lora.clone()) };
    let mut layout = Layout { arena, chooser, model, normed };
    let (tables, streams) = tables(&mut layout, c, w, plan, draft, index)?;
    let lora_embed =
        if tables.embedding.is_some() { layout.arena.lora_embedding() } else { Vec::new() };
    let Layout { arena, chooser, .. } = layout;
    let lora_groups = arena.lora_groups;
    let lora_bound: Vec<(u32, String)> =
        arena.lora_bound.into_iter().map(|(adapter, name)| (adapter as u32, name)).collect();
    let Arena { items, len, .. } = arena;
    let lora_adapters = opts.lora.as_ref().map_or(0, |l| l.len());
    let layouts = LayoutReport { decode_rows: model.decode_rows, ..chooser.finish() };
    Ok(Laid {
        items,
        len,
        tables,
        layouts,
        streams,
        lora_groups,
        lora_embed,
        lora_bound,
        lora_adapters,
    })
}

/// Lays out what `plan` gives device `index`: the rows of the embedding table
/// the draft chain picks and the head first (the largest matrices find room
/// behind them in the arena to be rearranged from), then the blocks, then
/// the MTP block.
fn tables<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    c: &Shape,
    w: &Tensors<'g>,
    plan: &DevicePlan,
    draft: Option<&DraftPlan>,
    index: usize,
) -> Result<(Tables, Option<StreamsW>), ModelError> {
    let model = layout.model;
    let own_draft = draft.filter(|d| d.device == index);
    // The next-token-prediction block and the rows of the embedding table its
    // chain picks from, when it drafts; the draft head for any drafter.
    let own_mtp = own_draft.filter(|d| d.mtp);
    let order = draft.and_then(|d| d.head_order.as_deref());
    // The embedding table stays on the host (`blocks/rows.rs`); the device
    // of the MTP block keeps the rows of the draft head, the tokens its chain
    // picks. A model with a head of its own has them as a matrix of their
    // own, laid out first like the head. A tied model has them in its head
    // (below).
    let tied = w.output.is_none();
    let chain_tokens = own_mtp.map(|d| match order {
        Some(order) => runs_of(&order[..d.head_rows as usize]),
        None => one(0..d.head_rows as usize),
    });
    let own_rows = match (&chain_tokens, tied) {
        (Some(rows), false) => Some(layout.kept(&w.embedding, rows.clone())),
        _ => None,
    };
    // The head's logits are wanted for the rows of a decode step and for
    // one row of a prompt. The MTP block reads the head's first rows as
    // a matrix of their own (the draft vocabulary): where those are not
    // all rows of the head here, they are laid out apart from the rest.
    let head_usage = Usage { decode_rows: model.decode_rows, prompt: false };
    let draft_rows = own_draft.map(|d| d.head_rows as usize);
    // A tied head with an MTP block here is one matrix in the file's
    // layout, so that its first rows are the rows of the draft head and of
    // the embedding the chain reads.
    let in_file = tied && own_mtp.is_some();
    let mut head_tokens = None;
    let head = if plan.head.is_empty() {
        None
    } else if let Some(order) = order {
        // The rows of this device's tokens in the head's order, as runs of
        // consecutive tokens.
        let tokens = &order[plan.head.start as usize..plan.head.end as usize];
        head_tokens = Some(layout.push(Source::Words(tokens.to_vec())));
        let parts = match draft_rows {
            Some(first) if first > 0 && first < tokens.len() => {
                vec![runs_of(&tokens[..first]), runs_of(&tokens[first..])]
            }
            _ => vec![runs_of(tokens)],
        };
        Some(head_rows(layout, w.head(), parts, head_usage, plan.head.start, in_file)?)
    } else {
        let rows = plan.head.start as usize..plan.head.end as usize;
        let parts = match draft_rows {
            Some(first) if first > 0 && first < rows.len() => {
                vec![one(rows.start..rows.start + first), one(rows.start + first..rows.end)]
            }
            _ => vec![one(rows)],
        };
        Some(head_rows(layout, w.head(), parts, head_usage, plan.head.start, in_file)?)
    };
    let kept = match (own_mtp, &head) {
        (Some(d), Some(head)) => Some(match own_rows {
            Some(rows) => KeptW { rows, tokens: head_tokens, shared_with_head: false },
            None => KeptW {
                rows: Mat { n_out: d.head_rows, ..head.parts[0] },
                tokens: head_tokens,
                shared_with_head: true,
            },
        }),
        (Some(_), None) => {
            return Err(ModelError::Invalid(
                "the MTP block's device holds no row of the output head".into(),
            ));
        }
        (None, _) => None,
    };
    // The rows of the embedding table for the device that embeds the step's
    // tokens, and for the MTP block's device (the last one of a layer split),
    // which keeps the rows its chain picks.
    let embedding = (plan.embedding || kept.is_some()).then(|| EmbedW {
        table: table_shape(&w.embedding),
        kept,
        embeds: plan.embedding,
    });
    let mut blocks = Vec::new();
    let mut streams = (c.n_stream > 1).then(StreamsW::default);
    for (layer, slice) in plan.blocks.iter().enumerate() {
        let Some(slice) = slice else { continue };
        blocks.push(block(layout, c, w, layer, slice)?);
        if let Some(streams) = &mut streams {
            let mixers = w.layers[layer].streams.as_ref().ok_or_else(|| {
                ModelError::Invalid(format!(
                    "layer {layer} of several streams has no stream mixers"
                ))
            })?;
            // The dense pipeline opens no model with a layer that lacks its feed-forward part.
            let ffn = mixers.ffn.as_ref().unwrap_or(&mixers.mixer);
            streams.blocks.push([&mixers.mixer, ffn].map(|mixer| stream_mixer(layout, mixer)));
        }
    }
    // A draft block of the model's kind reads its final mix for the model's head, which it holds
    // no row of (`part/block.rs`).
    if let Some(streams) = streams.as_mut().filter(|_| head.is_some() || w.inbound.is_some()) {
        let mixer = w.head_mixer.as_ref().ok_or_else(|| {
            ModelError::Invalid("a model of several streams without the mixer of its head".into())
        })?;
        streams.head = Some(stream_mixer(layout, mixer));
    }
    let output_norm = layout.floats(&w.output_norm);
    let draft_head = match (own_draft, &head) {
        (Some(plan), Some(head)) => Some(draft_head_of(plan, head)?),
        _ => None,
    };
    // A block of the model's own kind is a part of its own (`part/block.rs`): only the draft head
    // and the kept rows of the embedding table are here.
    let layer = w.mtp.as_ref().and_then(DraftBlock::layer);
    let mtp = match (own_mtp, &head, layer) {
        (Some(plan), Some(head), Some(n)) => Some(mtp(layout, c, n, &w.output_norm, plan, head)?),
        _ => None,
    };
    let inbound = w.inbound.as_ref().map(|i| inbound(layout, i)).transpose()?;
    let tables =
        Tables { blocks, embedding, output_norm, head, head_tokens, mtp, draft_head, inbound };
    Ok((tables, streams))
}

/// Lays out the input of a draft block of the model's own kind: the norms' weights and the two
/// projections, which read every row a launch of the block has.
fn inbound<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    i: &InboundTensors<'g>,
) -> Result<InboundW, ModelError> {
    let usage = Usage { decode_rows: 1, prompt: true };
    let mut projection = |p: &Columns<'g>| -> Result<Mat, ModelError> {
        let columns = one(p.columns.clone());
        let chosen =
            layout.choose(&[columns_shape(&p.matrix, &columns)?], usage, Prep::Launch, None)?;
        Ok(layout.columns(&p.matrix, columns, chosen[0]))
    };
    let (fc_embedding, fc_hidden) = (projection(&i.fc_embedding)?, projection(&i.fc_hidden)?);
    Ok(InboundW {
        norm_embedding: layout.floats(&i.norm_embedding),
        norm_hidden: layout.floats(&i.norm_hidden),
        fc_embedding,
        fc_hidden,
    })
}

/// Lays out a stream mixer: its norm's weights and its matrices in the file's layout, which the
/// fused read reads as they are (`blocks/mixer.rs`).
fn stream_mixer<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    m: &StreamMixerTensors<'g>,
) -> StreamMixerW {
    let m = m.low_rank().expect("the dense pipeline mixes streams by weights of low rank alone");
    StreamMixerW {
        norm: layout.floats(&m.norm),
        down: layout.arena.whole(&m.down),
        up: layout.arena.whole(&m.up),
        inject: m.inject.as_ref().map(|i| layout.arena.whole(i)),
    }
}

/// Lays out the rows of the output head `m` that a device holds ([`head_parts`]),
/// or, with `in_file`, as one matrix in the file's layout whatever is faster.
fn head_rows<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    m: &Matrix<'g>,
    parts: Vec<Vec<Range<usize>>>,
    usage: Usage,
    first_token: u32,
    in_file: bool,
) -> Result<HeadW, ModelError> {
    if !in_file {
        return head_parts(layout, m, parts, usage, first_token);
    }
    let n_out = parts.iter().flatten().map(|r| r.len()).sum::<usize>() as u32;
    layout.chooser.loose(m.ty());
    let part = layout.rows(m, parts.into_iter().flatten().collect(), WeightLayout::File);
    Ok(HeadW { parts: vec![part], n_out, first_token })
}

/// Lays out the rows of the output head `m` that a device holds, given as the
/// row ranges of one part or of two (the draft head, then the rest), each in
/// the layout that is faster for its product; the parts read one input, which
/// a launch of its own prepares. Two parts that both keep the file's layout
/// are laid out as one matrix, of which the first rows can be read alone.
fn head_parts<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    m: &Matrix<'g>,
    parts: Vec<Vec<Range<usize>>>,
    usage: Usage,
    first_token: u32,
) -> Result<HeadW, ModelError> {
    let shapes: Vec<MatrixShape> = parts.iter().map(|rows| rows_shape(m, rows)).collect();
    let n_out = shapes.iter().map(|s| s.1).sum();
    let chosen = layout.choose(&shapes, usage, Prep::Launch, None)?;
    let parts = if chosen.iter().all(|l| *l == WeightLayout::File) {
        vec![layout.rows(m, parts.into_iter().flatten().collect(), WeightLayout::File)]
    } else {
        parts.into_iter().zip(chosen).map(|(rows, l)| layout.rows(m, rows, l)).collect()
    };
    Ok(HeadW { parts, n_out, first_token })
}

/// The draft head: the first part of a head in two parts, or the first rows of
/// a head in one, which the file's layout lets a product read alone (a head in
/// its device layout is in one part only when the draft head is all of it).
fn draft_head_of(plan: &DraftPlan, head: &HeadW) -> Result<Mat, ModelError> {
    if plan.head_rows == 0 || plan.head_rows > head.n_out {
        return Err(ModelError::Invalid(format!(
            "a draft head of {} rows; the device holds {} rows of the head",
            plan.head_rows, head.n_out
        )));
    }
    let first = head.parts[0];
    let draft_head = match (head.parts.len(), first.layout) {
        (2, _) | (_, WeightLayout::File) => Mat { n_out: plan.head_rows, ..first },
        _ if plan.head_rows == first.n_out => first,
        _ => {
            return Err(ModelError::Invalid(
                "the draft head is a part of a head that lies in its device layout".into(),
            ));
        }
    };
    if head.parts.len() == 2 && plan.head_rows != first.n_out {
        return Err(ModelError::Invalid("the head was not cut at the draft head".into()));
    }
    Ok(draft_head)
}

/// Refuses, by its name, an attention the MTP layer does not compute: its step reads the gate
/// from the queries' matrix and rotates halves of a head against each other.
fn check_mtp(c: &Shape, a: &AttentionTensors<'_>) -> Result<(), ModelError> {
    let what = match a.gate {
        GateTensors::Own(_) => "an output gate in a matrix of its own",
        GateTensors::None => "no output gate",
        GateTensors::InQuery if c.attention.rope.normal => "rotated values in adjacent pairs",
        GateTensors::InQuery => return Ok(()),
    };
    Err(ModelError::Invalid(format!(
        "a next-token-prediction block whose attention has {what} is not implemented"
    )))
}

/// Lays out the MTP block: the model's next-token-prediction block with all
/// its heads, and the draft head as the first rows of `head`.
fn mtp<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    c: &Shape,
    n: &MtpTensors<'g>,
    output_norm: &[f32],
    plan: &DraftPlan,
    head: &HeadW,
) -> Result<MtpW, ModelError> {
    if n.embedding.is_some() || n.head.is_some() {
        return Err(ModelError::Invalid(
            "a next-token-prediction block with an embedding table or a head of its own is not \
             implemented"
                .into(),
        ));
    }
    check_mtp(c, &n.attention)?;
    let draft_head = draft_head_of(plan, head)?;
    let (d, ac) = (c.n_embd, &c.attention);
    let a = &n.attention;
    // A link of a chain is one row per sequence that drafts. The projections
    // and the keys and values also follow the model through every row of a
    // step, a prompt's included; the rest runs in the chains only. Every
    // input but SwiGLU's result is prepared by a launch of its own.
    let follows = Usage { decode_rows: 1, prompt: true };
    let chain = Usage { decode_rows: 1, prompt: false };
    let whole = |m: &Matrix<'g>| one(0..m.rows());
    let all = |m: &Matrix<'g>| one(0..m.cols());
    // Queries, keys and values read one input; in the chains all three, when
    // the block follows the model only the keys and the values.
    let qkv = layout.choose(
        &[
            rows_shape(&a.q, &whole(&a.q)),
            rows_shape(&a.k, &whole(&a.k)),
            rows_shape(&a.v, &whole(&a.v)),
        ],
        chain,
        Prep::Launch,
        None,
    )?;
    let out = layout.choose(&[columns_shape(&a.out, &all(&a.out))?], chain, Prep::Launch, None)?;
    let attention = AttentionW {
        n_head: ac.n_head as u32,
        n_kv: ac.n_head_kv as u32,
        q: layout.rows(&a.q, whole(&a.q), qkv[0]),
        gate: GateW::InQuery,
        k: layout.rows(&a.k, whole(&a.k), qkv[1]),
        v: layout.rows(&a.v, whole(&a.v), qkv[2]),
        out: layout.columns(&a.out, all(&a.out), out[0]),
        q_norm: a.q_norm.as_deref().map(|norm| layout.floats(norm)),
        k_norm: a.k_norm.as_deref().map(|norm| layout.floats(norm)),
        rope: true,
        normal_rope: false,
        indexer: None,
    };
    let (gate, up) = (n.ffn.swiglu_gate(), &n.ffn.up);
    let inner = layout.choose(
        &[rows_shape(gate, &whole(gate)), rows_shape(up, &whole(up))],
        chain,
        Prep::Launch,
        None,
    )?;
    let down_shape = columns_shape(&n.ffn.down, &all(&n.ffn.down))?;
    let down = layout.choose(&[down_shape], chain, Prep::Swiglu, None)?;
    let ffn = FfnW {
        gate: layout.rows(gate, whole(gate), inner[0]),
        up: layout.rows(up, whole(up), inner[1]),
        down: layout.columns(&n.ffn.down, all(&n.ffn.down), down[0]),
    };
    let halves =
        [columns_shape(&n.projection, &one(0..d))?, columns_shape(&n.projection, &one(d..2 * d))?];
    let proj_e = layout.choose(&halves[..1], follows, Prep::Launch, None)?;
    let proj_h = layout.choose(&halves[1..], follows, Prep::Launch, None)?;
    Ok(MtpW {
        proj_e: layout.columns(&n.projection, one(0..d), proj_e[0]),
        proj_h: layout.columns(&n.projection, one(d..2 * d), proj_h[0]),
        enorm: layout.floats(&n.embedding_norm),
        hnorm: layout.floats(&n.hidden_norm),
        head_norm: layout.floats(n.head_norm.as_deref().unwrap_or(output_norm)),
        block: BlockW {
            layer: c.n_layer(),
            attn_norm: layout.floats(&n.mixer_norm),
            post_norm: layout.floats(&n.ffn_norm),
            attn_post_norm: None,
            ffn_post_norm: None,
            mixer: MixerW::Attention(attention),
            ffn: Some(ffn),
        },
        head: draft_head,
    })
}

fn block<'g, B: Gpu>(
    layout: &mut Layout<'g, '_, B>,
    c: &Shape,
    w: &Tensors<'g>,
    layer: usize,
    slice: &BlockSlice,
) -> Result<BlockW, ModelError> {
    let l = &w.layers[layer];
    let (usage, normed) = (layout.model, layout.normed);
    // The half blocks of this block: the devices of a tensor split meet
    // after each.
    let (mixer_half, ffn_half) = (Some(2 * layer as u32), Some(2 * layer as u32 + 1));
    let attn_norm = layout.floats(&l.mixer_norm);
    let post_norm = layout.floats(&l.ffn_norm);
    let attn_post_norm = l.post_mixer_norm.as_deref().map(|w| layout.floats(w));
    let ffn_post_norm = l.post_ffn_norm.as_deref().map(|w| layout.floats(w));
    let heads = slice.heads.start as usize..slice.heads.end as usize;
    let mixer = match &l.mixer {
        _ if heads.is_empty() => MixerW::Empty,
        MixerTensors::Recurrent(r) => {
            let rc = &c.recurrent;
            let qkv = r.qkv.one();
            let values = value_ranges(c, &slice.heads, rc.head_v_dim);
            let per_head = value_ranges(c, &slice.heads, 1);
            let channels = rc.channels(&heads);
            let k = rc.conv_kernel;
            let taps: Vec<f32> =
                channels.iter().flat_map(|r| r.start * k..r.end * k).map(|i| r.conv[i]).collect();
            let shape = rc.kernel_shape(heads.len());
            // The four projections read the norm of the residual stream; the
            // output projection reads what the gated norm writes for it.
            let read = layout.choose(
                &[
                    rows_shape(qkv, &channels),
                    rows_shape(&r.gate, &values),
                    rows_shape(&r.beta, &per_head),
                    rows_shape(&r.alpha, &per_head),
                ],
                usage,
                normed,
                mixer_half,
            )?;
            let gated = Prep::GatedNorm { heads: shape.n_v_heads, width: shape.head_v_dim };
            let out =
                layout.choose(&[columns_shape(&r.out, &values)?], usage, gated, mixer_half)?;
            MixerW::Recurrent(RecurrentW {
                shape,
                qkv: ProjectionW::One(layout.rows(qkv, channels, read[0])),
                z: layout.rows(&r.gate, values.clone(), read[1]),
                beta: layout.rows(&r.beta, per_head.clone(), read[2]),
                alpha: layout.rows(&r.alpha, per_head.clone(), read[3]),
                out: layout.columns(&r.out, values, out[0]),
                taps: layout.floats(&taps),
                dt_bias: layout.floats(&gather(&r.dt_bias, &per_head)),
                ssm_a: layout.floats(&gather(&r.a, &per_head)),
                ssm_norm: layout.floats(&r.norm),
                norm_heads: 1,
            })
        }
        MixerTensors::Attention(a) => {
            let ac = &c.attention;
            let (h, per_kv) = (ac.head_dim, ac.n_head / ac.n_head_kv);
            let q_heads = heads.start * per_kv..heads.end * per_kv;
            let q_rows = match a.gate {
                GateTensors::InQuery => one(q_heads.start * 2 * h..q_heads.end * 2 * h),
                GateTensors::Own(_) | GateTensors::None => one(q_heads.start * h..q_heads.end * h),
            };
            let gate_rows = one(q_heads.start * h..q_heads.end * h);
            let kv_rows = one(heads.start * h..heads.end * h);
            let out_columns = one(q_heads.start * h..q_heads.end * h);
            // Queries, keys, values and a gate of its own read the norm of the residual
            // stream; the output projection reads what attention computed, prepared by a
            // launch of its own.
            let mut shapes = vec![
                rows_shape(&a.q, &q_rows),
                rows_shape(&a.k, &kv_rows),
                rows_shape(&a.v, &kv_rows),
            ];
            if let GateTensors::Own(gate) = &a.gate {
                shapes.push(rows_shape(gate, &gate_rows));
            }
            let read = layout.choose(&shapes, usage, normed, mixer_half)?;
            let gate = match &a.gate {
                GateTensors::InQuery => GateW::InQuery,
                GateTensors::Own(gate) => GateW::Own(layout.rows(gate, gate_rows, read[3])),
                GateTensors::None => GateW::None,
            };
            let out_shape = columns_shape(&a.out, &out_columns)?;
            let out = layout.choose(&[out_shape], usage, Prep::Launch, mixer_half)?;
            // The indexer's two projections read the norm of the residual stream too. Every
            // device that holds heads of the layer holds the whole indexer and selects the
            // same cells for its heads (a tensor split runs it on every device).
            let indexer = match &a.indexer {
                None => None,
                Some(ix) => {
                    let described = ix.checked(c, layer).map_err(ModelError::Invalid)?;
                    let (q_rows, k_rows) = (one(0..ix.q.rows()), one(0..ix.k.rows()));
                    let (q_shape, k_shape) =
                        (rows_shape(&ix.q, &q_rows), rows_shape(&ix.k, &k_rows));
                    // Queries of the normed input read what a launch in front of them prepares.
                    let (q_layout, k_layout) = match described.query_norm {
                        QueryNorm::Input => {
                            let q = layout.choose(&[q_shape], usage, Prep::Launch, mixer_half)?;
                            (q[0], layout.choose(&[k_shape], usage, normed, mixer_half)?[0])
                        }
                        QueryNorm::Heads | QueryNorm::None => {
                            let read =
                                layout.choose(&[q_shape, k_shape], usage, normed, mixer_half)?;
                            (read[0], read[1])
                        }
                    };
                    let q = layout.rows(&ix.q, q_rows, q_layout);
                    let k = layout.rows(&ix.k, k_rows, k_layout);
                    let q_norm = layout.floats(&ix.q_norm.values());
                    let k_norm = layout.floats(&ix.k_norm.values());
                    let weights = match &ix.weights {
                        None => None,
                        Some(m) => {
                            let rows = one(0..m.rows());
                            let shape = rows_shape(m, &rows);
                            let read = layout.choose(&[shape], usage, normed, mixer_half)?;
                            Some(layout.rows(m, rows, read[0]))
                        }
                    };
                    let query_norm = described.query_norm;
                    Some(IndexerW { q, k, q_norm, k_norm, weights, query_norm })
                }
            };
            MixerW::Attention(AttentionW {
                n_head: q_heads.len() as u32,
                n_kv: heads.len() as u32,
                q: layout.rows(&a.q, q_rows, read[0]),
                gate,
                k: layout.rows(&a.k, kv_rows.clone(), read[1]),
                v: layout.rows(&a.v, kv_rows, read[2]),
                out: layout.columns(&a.out, out_columns, out[0]),
                q_norm: a.q_norm.as_deref().map(|norm| layout.floats(norm)),
                k_norm: a.k_norm.as_deref().map(|norm| layout.floats(norm)),
                rope: c.rotates(layer),
                normal_rope: ac.rope.normal,
                indexer,
            })
        }
    };
    let rows = slice.ffn.start as usize..slice.ffn.end as usize;
    let ffn = if rows.is_empty() {
        None
    } else {
        let ffn = l.ffn.dense();
        let (gate, up, down) = (ffn.swiglu_gate(), &ffn.up, &ffn.down);
        let rows = one(rows);
        // Gate and up read the norm of the residual stream; down reads what
        // SwiGLU writes for it.
        let inner = [rows_shape(gate, &rows), rows_shape(up, &rows)];
        let read = layout.choose(&inner, usage, normed, ffn_half)?;
        let fused = layout.choose(&[columns_shape(down, &rows)?], usage, Prep::Swiglu, ffn_half)?;
        Some(FfnW {
            gate: layout.rows(gate, rows.clone(), read[0]),
            up: layout.rows(up, rows.clone(), read[1]),
            down: layout.columns(down, rows, fused[0]),
        })
    };
    Ok(BlockW { layer, attn_norm, post_norm, attn_post_norm, ffn_post_norm, mixer, ffn })
}

#[cfg(test)]
mod tests {
    //! The arenas the loader lays out, compared with the layouts recorded before the pipeline
    //! read the tensors by role (`docs/dev/architecture/pipelines.md`, step 5). They open a GPU
    //! (the chooser measures its paths even when the layouts are fixed), so they run only with
    //! `ARES_TEST_CUDA=1`: the cut-arena test uses the synthetic served `qwen35` model, and the
    //! recorded-layout test `ARES_TEST_DRAFT_MODEL` (a 27B with its MTP block).

    use ares_cuda::Wait;
    use ares_gguf::Gguf;
    use ares_runtime::Split;
    use sha2::{Digest as _, Sha256};

    use super::*;
    use crate::blocks::arena::hash_source;
    use crate::dense::Placement;
    use crate::qwen35::{Config, Weights};

    /// What the arenas of the 27B with its MTP block hashed to before step 5.
    const MTP_BEFORE: &str = "f13ababddb7541961ec801d5d159e62e3325445b5bf11f5462731291a4bc5212";

    /// What the arenas of the synthetic served model with a tied head and no
    /// MTP block hash to; the old small model's hash was dropped with it.
    const SYNTHETIC_BEFORE: &str =
        "7ffd9e30a6631336f61fdb99411913c47110797aa0b90a6b93a0cea655b9bc86";

    /// Every byte the arena gets and from where, and the tables that name them: the offset,
    /// length, rearrangement and source of each tensor, in order.
    fn describe(laid: &Laid<'_>, base: usize, with_mtp: bool) -> String {
        let mut hash = Sha256::new();
        for item in &laid.items {
            hash.update(format!("\n{} {} {:?} ", item.at, item.source.len(), item.rearrange));
            hash_source(&mut hash, &item.source, base);
        }
        // The tables as they printed when the digests were taken: without the fields added since,
        // where they say that a model has none of it (an indexer; an adapter; a matrix's factor; Muse
        // Glimmer's second norms, a gate apart from the queries, layers without rotation and its pairing of
        // the rotated values; the delta product's updates, narrower values and norm of each head).
        // One that says otherwise stays, and changes the digest. The digest
        // of the MTP block's model is older than a hand-over's weights (#297), which the other one
        // names.
        let mut tables = format!("{:?}", laid.tables);
        let no_adapter = format!(", lora: {}", weights::NO_LORA);
        for absent in [
            ", indexer: None",
            no_adapter.as_str(),
            ", factor: 1.0",
            ", attn_post_norm: None, ffn_post_norm: None",
            ", gate: InQuery",
            ", rope: true, normal_rope: false",
            ", head_v_dim: 128, updates: 1",
            ", norm_heads: 1",
        ] {
            tables = tables.replace(absent, "");
        }
        // A recurrent block's queries, keys and values, which may be three matrices since.
        let mut pieces = tables.split("qkv: One(");
        let first = pieces.next().unwrap_or_default().to_owned();
        tables = pieces.fold(first, |text, rest| {
            let mut depth = 1;
            let end = rest.find(|c| {
                depth += i32::from(c == '(') - i32::from(c == ')');
                depth == 0
            });
            let (matrix, behind) = rest.split_at(end.expect("a closing bracket"));
            text + "qkv: " + matrix + &behind[1..]
        });
        if with_mtp {
            tables = tables.replace(", inbound: None", "");
        }
        // An attention's norms, which a layer may lack since, printed as bare offsets.
        for norm in ["q_norm: Some(", "k_norm: Some("] {
            let mut pieces = tables.split(norm);
            let first = pieces.next().unwrap_or_default().to_owned();
            let bare = norm.trim_end_matches("Some(");
            tables = pieces.fold(first, |text, rest| text + bare + &rest.replacen(')', "", 1));
        }
        hash.update(format!("{} {tables}", laid.len));
        format!("{:x}", hash.finalize())
    }

    /// The digest of the arenas of every device of a single device, a tensor split and a layer
    /// split of the model at `path`, with its MTP block where it has one (once with a draft
    /// vocabulary), in the file's layout and in the device layout.
    fn digest(path: &std::ffi::OsStr) -> String {
        let gguf = Gguf::open(path).unwrap();
        let base = gguf.tensors().iter().map(|t| gguf.data(t).as_ptr() as usize).min().unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        let c = config.shape();
        let w: Tensors<'_> = Weights::load(&gguf, &config).unwrap().into();
        let device = ares_cuda::Device::open(0, Wait::Block).unwrap();
        let kernels = <Cuda as Gpu>::Kernels::load(&device).unwrap();
        let layers = <Cuda as Gpu>::LayerKernels::load(&device).unwrap();

        let halves = [0.5, 0.5];
        let mut placements = vec![
            ("single", Placement::single(&c)),
            ("tensor", Placement::tensor(&c, &halves).unwrap()),
            ("layer", Placement::layer(&c, &w, &halves).unwrap()),
        ];
        if c.n_nextn == 1 {
            // Every seventh token, the last first: a draft vocabulary reorders the head.
            let vocabulary: Vec<u32> = (0..c.n_vocab as u32).step_by(7).rev().collect();
            placements = vec![
                ("single, MTP", Placement::single(&c).with_mtp(&c, None).unwrap()),
                ("single, MTP, vocabulary", {
                    Placement::single(&c).with_mtp(&c, Some(&vocabulary)).unwrap()
                }),
                (
                    "tensor, MTP",
                    Placement::tensor(&c, &halves).unwrap().with_mtp(&c, None).unwrap(),
                ),
                ("layer, MTP", {
                    Placement::layer(&c, &w, &halves).unwrap().with_mtp(&c, None).unwrap()
                }),
            ];
        }
        let mut all = Sha256::new();
        for layouts in [Layouts::File, Layouts::Device] {
            for (name, placement) in &placements {
                let merged = placement.split == Split::Tensor && placement.n_devices() > 1;
                for (index, plan) in placement.devices.iter().enumerate() {
                    let opts = LoadOptions {
                        layouts,
                        lora: None,
                        precision: Precision::Fast,
                        decode_rows: 1,
                        prompt_rows: 512,
                        step_rows: 512,
                        gangs: Gangs::Never,
                        merged,
                    };
                    let draft = placement.draft.as_ref();
                    let laid = lay_out::<Cuda>(
                        &device, &kernels, &layers, &c, &w, plan, draft, index, opts, None,
                    )
                    .unwrap();
                    let digest = describe(&laid, base, c.n_nextn == 1);
                    eprintln!("{layouts:?} {name}, device {index}: {} bytes, {digest}", laid.len);
                    all.update(digest);
                }
            }
        }
        format!("{:x}", all.finalize())
    }

    /// Each tensor of `items` as the arena of `weights` holds it on the device: its bytes in its
    /// layout, from its offset.
    fn tensors(weights: &DeviceWeights<Cuda>, items: &[Item<'_>]) -> Vec<Vec<u8>> {
        items
            .iter()
            .map(|item| {
                let len = match item.rearrange {
                    Some((ty, n_out, n_in)) => {
                        <Cuda as Gpu>::Kernels::layout_bytes(ty, WeightLayout::Device, n_out, n_in)
                            .unwrap()
                    }
                    None => item.source.len(),
                };
                let mut bytes = vec![0u8; len as usize];
                weights.arena.read(item.at, &mut bytes).unwrap();
                bytes
            })
            .collect()
    }

    /// #257: an arena larger than the device's largest buffer is held in several, cut where
    /// tensors begin, and every tensor gets the bytes it gets in one buffer, the matrices
    /// rearranged into the device layout too (whose file form takes the end of the arena for a
    /// moment, or a scratch buffer where that end lies across a cut).
    #[test]
    fn an_arena_cut_into_buffers_holds_every_tensor_as_one_buffer_does() {
        if std::env::var_os("ARES_TEST_CUDA").is_none() {
            eprintln!("skipped: set ARES_TEST_CUDA=1");
            return;
        }
        let dir = ares_testing::temp::TempDir::new("dense-load");
        let path = dir.file(
            "served.gguf",
            &crate::qwen35::synthetic::Synthetic::new(crate::qwen35::synthetic::Shape::served())
                .bytes(),
        );
        let gguf = Gguf::open(&path).unwrap();
        let config = Config::from_gguf(&gguf).unwrap();
        let c = config.shape();
        let w: Tensors<'_> = Weights::load(&gguf, &config).unwrap().into();
        let device = ares_cuda::Device::open(0, Wait::Block).unwrap();
        let kernels = <Cuda as Gpu>::Kernels::load(&device).unwrap();
        let layers = <Cuda as Gpu>::LayerKernels::load(&device).unwrap();
        let placement = Placement::single(&c);
        let opts = LoadOptions {
            layouts: Layouts::Device,
            lora: None,
            precision: Precision::Fast,
            decode_rows: 1,
            prompt_rows: 512,
            step_rows: 512,
            gangs: Gangs::Never,
            merged: false,
        };
        let lay = || {
            let plan = &placement.devices[0];
            lay_out::<Cuda>(&device, &kernels, &layers, &c, &w, plan, None, 0, opts.clone(), None)
                .unwrap()
        };
        let laid = lay();
        assert!(laid.items.iter().any(|item| item.rearrange.is_some()), "no matrix rearranged");
        // The smallest limit the tensors allow, past a fifth of the arena.
        let bytes = laid.len.next_multiple_of(ALIGN);
        let mut ends: Vec<u64> = laid.items.iter().map(|item| item.at).collect();
        ends.push(bytes);
        let widest = ends.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap();
        let limit = widest.max(bytes / 5);
        let mut ledger = Ledger::new("test", u64::MAX);
        let one = DeviceWeights::upload(&device, &kernels, &mut ledger, "one", lay(), u64::MAX);
        let cut = DeviceWeights::upload(&device, &kernels, &mut ledger, "cut", lay(), limit);
        let (one, cut) = (one.unwrap(), cut.unwrap());
        assert_eq!(one.arena.buffers(), 1);
        assert!(cut.arena.buffers() > 1, "{} buffers of {limit} bytes", cut.arena.buffers());
        let (one, cut) = (tensors(&one, &laid.items), tensors(&cut, &laid.items));
        for (i, (a, b)) in one.iter().zip(&cut).enumerate() {
            assert!(a == b, "tensor {i} at {} differs in the cut arena", laid.items[i].at);
        }
    }

    /// The MTP layer computes one form of attention: another the description can say is refused
    /// by its name, not computed as that one.
    #[test]
    fn an_mtp_block_of_another_attention_is_refused_by_name() {
        let cases = crate::synthetic::made_up("qwen35");
        let case = cases.iter().find(|case| case.name == "attention").unwrap();
        let dir = ares_testing::temp::TempDir::new("dense-load-mtp");
        let gguf = Gguf::open(dir.file("model.gguf", &case.file)).unwrap();
        let (mut shape, tensors) = case.describe(&gguf);
        let MixerTensors::Attention(attention) = &tensors.layers[0].mixer else {
            panic!("the first layer is an attention layer");
        };
        let with = |gate| AttentionTensors { gate, ..attention.clone() };
        let refused =
            |c: &Shape, a: &AttentionTensors<'_>| check_mtp(c, a).unwrap_err().to_string();
        assert!(check_mtp(&shape, attention).is_ok());
        let own = with(GateTensors::Own(attention.v));
        assert!(refused(&shape, &own).contains("an output gate in a matrix of its own"));
        assert!(refused(&shape, &with(GateTensors::None)).contains("no output gate"));
        shape.attention.rope.normal = true;
        assert!(refused(&shape, attention).contains("rotated values in adjacent pairs"));
    }

    #[test]
    fn the_arenas_are_laid_out_byte_for_byte_as_before() {
        let Some(_) = std::env::var_os("ARES_TEST_CUDA") else {
            eprintln!("skipped: set ARES_TEST_CUDA=1");
            return;
        };
        for (variable, before) in [("ARES_TEST_DRAFT_MODEL", MTP_BEFORE)] {
            let Some(path) = std::env::var_os(variable) else {
                eprintln!("skipped: set {variable}");
                continue;
            };
            let all = digest(&path);
            eprintln!("{variable}: {all}");
            assert_eq!(all, before, "the arenas of {variable} are laid out differently");
        }
        let dir = ares_testing::temp::TempDir::new("layout-synthetic");
        let shape = crate::qwen35::synthetic::Shape {
            tied: true,
            ..crate::qwen35::synthetic::Shape::served()
        };
        let path =
            dir.file("served-tied.gguf", &crate::qwen35::synthetic::Synthetic::new(shape).bytes());
        let all = digest(path.as_os_str());
        eprintln!("synthetic served tied: {all}");
        assert_eq!(
            all, SYNTHETIC_BEFORE,
            "the arenas of the synthetic served model are laid out differently"
        );
    }
}
