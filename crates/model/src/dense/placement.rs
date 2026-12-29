//! Where the weights of a model go: which device holds which part of which
//! block. Pure bookkeeping, no device is touched here.
//!
//! - **Single**: one device holds everything.
//! - **Tensor split**: every device holds a slice of every block and computes
//!   a partial result of the block's two outputs, which are summed across the
//!   devices. A slice is a narrower block of the same architecture:
//!   - of a recurrent block, some key heads with all value heads that read
//!     them (value head `h` reads key head `h mod n_k_heads`), in units of
//!     two key heads, so that the columns of the output projection a device
//!     holds are whole blocks of 256 values;
//!   - of an attention block, some KV heads with their query heads;
//!   - of the feed-forward part, some of its inner rows, in units of 256.
//!
//!   The share of a device is a parameter. A matrix cannot follow it exactly
//!   (an attention block of four KV heads has five possible cuts), so the
//!   rounding error of one block is carried into the next and the shares hold
//!   over the model.
//!
//!   The devices of a tensor split meet at every sum, twice per block, and a
//!   device that is early waits. With one share for the whole model the
//!   halves are not balanced one by one: the types of the matrices differ
//!   from block to block, and so does what each card makes of them.
//!   [`Placement::tensor_by_half`] takes a share per half block instead
//!   ([`HalfShares`], from measured times) and cuts each half at the unit
//!   nearest to it.
//!
//!   The KV heads of the attention blocks can follow shares of their own
//!   ([`Placement::tensor_with_attention`]): a head takes its query heads,
//!   its slice of the four projections, its K and V and its attention work
//!   to the device that holds it. K and V of every cell lie where the heads
//!   are, so these shares decide which device's memory a page of context
//!   takes, apart from where the weights are.
//! - **Layer split**: each device holds a range of whole blocks, the first one
//!   embeds the tokens and the last one holds the output head.

use std::ops::Range;
use std::sync::Arc;

use ares_runtime::Split;

use crate::blocks::head::HeadView;
use crate::files::Matrix;
use crate::pipeline::Shape;
use crate::pipeline::shape::LayerKind;
use crate::pipeline::tensors::{IndexerTensors, MixerTensors, Tensors};

/// Inner rows of the feed-forward part per unit of a tensor split: the block
/// of the quantized types, so that the columns of the down projection a device
/// holds are whole blocks.
pub const FFN_UNIT: u32 = 256;

/// What one device holds of one block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSlice {
    /// The key heads of a recurrent block or the KV heads of an attention
    /// block that this device computes. May be empty.
    pub heads: Range<u32>,
    /// The inner rows of the feed-forward part that this device computes.
    pub ffn: Range<u32>,
}

/// What one device holds of the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePlan {
    /// Per block of the model its slice here, or `None` when the block is on
    /// another device.
    pub blocks: Vec<Option<BlockSlice>>,
    /// Whether the device embeds the step's tokens. The table itself lies in
    /// host memory; the device keeps the rows the draft chain can pick
    /// ([`Placement::kept_rows`]).
    pub embedding: bool,
    /// The rows of the output head this device computes logits for. Row `r`
    /// is token `r` unless a draft vocabulary reorders the head
    /// ([`DraftPlan::head_order`]).
    pub head: Range<u32>,
}

/// The devices' shares of every half block of a tensor split.
#[derive(Clone, Debug, PartialEq)]
pub struct HalfShares {
    /// Per block: the devices' shares of its mixer.
    pub mixer: Vec<Vec<f64>>,
    /// Per block: the devices' shares of its feed-forward part.
    pub ffn: Vec<Vec<f64>>,
}

/// Why a placement cannot be built.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("placement: {0}")]
pub struct PlacementError(pub String);

/// How a model is spread over devices.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// The kind of split.
    pub split: Split,
    /// One plan per device.
    pub devices: Vec<DevicePlan>,
    /// Where the model's MTP block is, when it drafts
    /// ([`Placement::with_mtp`]).
    pub draft: Option<DraftPlan>,
}

/// The place of the MTP block, with which the model drafts its own next
/// tokens, and of the head view every drafter reads.
///
/// The whole block, like a DFlash drafter, is on one device, the one with the first rows of the
/// output head: the device that embeds alone or under a tensor split, the
/// last one under a layer split. A chain must not cross to another device
/// between its links: each reads the row of the embedding table of the token
/// the link before picked, which that device keeps, and the draft head. A
/// draft vocabulary puts the rows of its tokens first, so the draft head reads
/// those rows only and takes no memory of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftPlan {
    /// The device that holds the block.
    pub device: usize,
    /// The order of the output head's rows when a draft vocabulary changes
    /// it: row `r` of the head is token `head_order[r]`. A device's
    /// [`DevicePlan::head`] counts rows in this order. `None`: row `r` is
    /// token `r`.
    pub head_order: Option<Arc<[u32]>>,
    /// The rows of the head on `device` (its first ones) that the draft head
    /// reads.
    pub head_rows: u32,
    /// Whether the next-token-prediction block drafts. Without it the plan is
    /// the draft head of a drafter from a file of its own (DFlash), which runs
    /// on the same device for the same reasons: it embeds the newest token and
    /// reads the head's first rows.
    pub mtp: bool,
}

/// The cut points of `units` units over devices with the cumulative shares
/// `cumulative` (the last one is 1), with the rounding error of earlier calls
/// carried in `carry` (one per inner boundary).
fn cuts(units: u32, cumulative: &[f64], carry: &mut [f64]) -> Vec<u32> {
    let mut out = vec![0u32];
    for (j, c) in cumulative.iter().enumerate() {
        let cut = if j + 1 == cumulative.len() {
            units
        } else {
            let ideal = c * f64::from(units);
            let previous = *out.last().unwrap_or(&0);
            let cut = ((ideal + carry[j]).round().max(0.0) as u32).clamp(previous, units);
            carry[j] += ideal - f64::from(cut);
            cut
        };
        out.push(cut);
    }
    out
}

fn check_shares(shares: &[f64]) -> Result<Vec<f64>, PlacementError> {
    if shares.is_empty() || shares.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err(PlacementError(format!("shares {shares:?} are not usable")));
    }
    let total: f64 = shares.iter().sum();
    if total <= 0.0 {
        return Err(PlacementError("the shares add up to nothing".into()));
    }
    let mut running = 0.0;
    Ok(shares
        .iter()
        .map(|s| {
            running += s / total;
            running
        })
        .collect())
}

/// The device of each of the blocks of `blocks` bytes, in ranges: as near to the devices'
/// `cumulative` shares of `total` bytes as whole blocks come, and at least one block a device (at
/// most as many devices as blocks).
fn blocks_of(blocks: &[u64], cumulative: &[f64], total: f64) -> Vec<usize> {
    let n = cumulative.len();
    let (mut device, mut held, mut used) = (0, 0, 0.0);
    let mut of = Vec::with_capacity(blocks.len());
    for (layer, bytes) in blocks.iter().enumerate() {
        // A block goes to the next device when more than half of it lies past this device's
        // share, or when the devices after this one need every block that is left.
        let past = used + *bytes as f64 / 2.0 > cumulative[device] * total;
        let needed = blocks.len() - layer < n - device;
        if device + 1 < n && held > 0 && (past || needed) {
            (device, held) = (device + 1, 0);
        }
        of.push(device);
        held += 1;
        used += *bytes as f64;
    }
    of
}

pub(super) fn matrix_bytes(m: &Matrix<'_>) -> u64 {
    m.bytes().len() as u64
}

/// The stored bytes of block `layer`: of its mixer and of its feed-forward
/// part.
pub(super) fn block_parts(w: &Tensors<'_>, layer: usize) -> (u64, u64) {
    layer_parts(&w.layers[layer])
}

/// The stored bytes of layer `l`: of its mixer and of its feed-forward part.
pub(super) fn layer_parts(l: &crate::pipeline::LayerTensors<'_>) -> (u64, u64) {
    // A residual of several streams reads and writes each half through a stream mixer of its
    // own, which goes with the half.
    let (mixer_streams, ffn_streams) = l.streams.as_ref().map_or((0, 0), |s| {
        (stream_mixer_bytes(&s.mixer), s.ffn.as_ref().map_or(0, stream_mixer_bytes))
    });
    let ffn = l.ffn.dense();
    let ffn = ffn.matrices().map(matrix_bytes).sum::<u64>() + ffn_streams;
    let mixer = mixer_streams
        + match &l.mixer {
            MixerTensors::Recurrent(r) => {
                r.qkv.matrices().map(matrix_bytes).sum::<u64>()
                    + matrix_bytes(&r.gate)
                    + matrix_bytes(&r.beta)
                    + matrix_bytes(&r.alpha)
                    + matrix_bytes(&r.out)
            }
            MixerTensors::Attention(a) => {
                matrix_bytes(&a.q)
                    + a.gate.own().map_or(0, matrix_bytes)
                    + matrix_bytes(&a.k)
                    + matrix_bytes(&a.v)
                    + matrix_bytes(&a.out)
                    + a.indexer.as_deref().map_or(0, indexer_bytes)
            }
        };
    (mixer, ffn)
}

/// The stored bytes of an indexer's matrices.
fn indexer_bytes(ix: &IndexerTensors<'_>) -> u64 {
    matrix_bytes(&ix.q) + matrix_bytes(&ix.k) + ix.weights.as_ref().map_or(0, matrix_bytes)
}

/// The stored bytes of block `layer` that every device holding a share of a half holds whole: the
/// stream mixer of each half (a residual of several streams), and the indexer of an attention
/// mixer. Part of [`block_parts`]'s.
pub(super) fn block_whole_parts(w: &Tensors<'_>, layer: usize) -> (u64, u64) {
    let l = &w.layers[layer];
    let (mixer_streams, ffn_streams) = l.streams.as_ref().map_or((0, 0), |s| {
        (stream_mixer_bytes(&s.mixer), s.ffn.as_ref().map_or(0, stream_mixer_bytes))
    });
    let indexer = match &l.mixer {
        MixerTensors::Attention(a) => a.indexer.as_deref().map_or(0, indexer_bytes),
        MixerTensors::Recurrent(_) => 0,
    };
    (mixer_streams + indexer, ffn_streams)
}

/// The stored bytes of a draft block of the model's own kind: its layer, its input's
/// projections (columns of a stored matrix) and its final mixer.
pub(super) fn streams_block_bytes(b: &crate::pipeline::StreamsBlockTensors<'_>) -> u64 {
    let (mixer, ffn) = layer_parts(&b.layer);
    let columns = |c: &crate::pipeline::Columns<'_>| {
        (matrix_bytes(&c.matrix) * c.columns.len() as u64).div_ceil(c.matrix.cols().max(1) as u64)
    };
    mixer
        + ffn
        + columns(&b.inbound.fc_embedding)
        + columns(&b.inbound.fc_hidden)
        + stream_mixer_bytes(&b.output_mixer)
}

/// The stored bytes of a stream mixer's matrices.
pub(super) fn stream_mixer_bytes(m: &crate::pipeline::tensors::StreamMixerTensors<'_>) -> u64 {
    m.low_rank().map_or(0, |m| {
        matrix_bytes(&m.down) + matrix_bytes(&m.up) + m.inject.as_ref().map_or(0, matrix_bytes)
    })
}

/// The stored bytes of block `layer`.
fn block_bytes(w: &Tensors<'_>, layer: usize) -> u64 {
    let (mixer, ffn) = block_parts(w, layer);
    ffn + mixer
}

impl Placement {
    /// Everything on one device.
    pub fn single(c: &Shape) -> Self {
        let a = &c.attention;
        let r = &c.recurrent;
        let blocks = (0..c.n_layer())
            .map(|layer| {
                let heads = if c.is_attention(layer) { a.n_head_kv } else { r.n_k_heads };
                Some(BlockSlice { heads: 0..heads as u32, ffn: 0..c.n_ff(layer) as u32 })
            })
            .collect();
        Self {
            split: Split::Single,
            devices: vec![DevicePlan { blocks, embedding: true, head: 0..c.n_vocab as u32 }],
            draft: None,
        }
    }

    /// A tensor split: device `i` holds about `shares[i]` of every matrix
    /// (the shares are normalised to add up to 1). The first device embeds;
    /// the head is cut by tokens.
    pub fn tensor(c: &Shape, shares: &[f64]) -> Result<Self, PlacementError> {
        Self::tensor_cut(c, shares, None, None)
    }

    /// A tensor split whose attention blocks follow shares of their own:
    /// device `i` holds about `attention[i]` of the KV heads of every
    /// attention block, with their query heads, their slices of the
    /// projections and their K and V, and about `shares[i]` of everything
    /// else. A block's cut is at whole heads; what its rounding leaves is
    /// carried into the next attention block, so that over all of them a
    /// device's heads are within one of its share (with an indexer every
    /// block takes the nearest cut, the same in all). A share of 0 leaves a
    /// device without attention heads.
    pub fn tensor_with_attention(
        c: &Shape,
        shares: &[f64],
        attention: &[f64],
    ) -> Result<Self, PlacementError> {
        if attention.len() != shares.len() {
            return Err(PlacementError(format!(
                "{} shares of the attention heads for {} devices",
                attention.len(),
                shares.len()
            )));
        }
        Self::tensor_cut(c, shares, None, Some(attention))
    }

    /// A tensor split with a share per half block: device `i` holds about
    /// `halves.mixer[l][i]` of the mixer of block `l` and `halves.ffn[l][i]`
    /// of its feed-forward part, each cut at the nearest unit, and
    /// `shares[i]` of the head.
    pub fn tensor_by_half(
        c: &Shape,
        shares: &[f64],
        halves: &HalfShares,
    ) -> Result<Self, PlacementError> {
        let fits = |per_block: &Vec<Vec<f64>>| {
            per_block.len() == c.n_layer() && per_block.iter().all(|s| s.len() == shares.len())
        };
        if !fits(&halves.mixer) || !fits(&halves.ffn) {
            return Err(PlacementError(format!(
                "shares per half block are needed for {} blocks and {} devices",
                c.n_layer(),
                shares.len()
            )));
        }
        Self::tensor_cut(c, shares, Some(halves), None)
    }

    fn tensor_cut(
        c: &Shape,
        shares: &[f64],
        halves: Option<&HalfShares>,
        attention: Option<&[f64]>,
    ) -> Result<Self, PlacementError> {
        let cumulative = check_shares(shares)?;
        let of_attention = attention.map(check_shares).transpose()?;
        let n = shares.len();
        if n == 1 {
            return Ok(Self::single(c));
        }
        let (a, r) = (&c.attention, &c.recurrent);
        if let Some(ff) = (0..c.n_layer())
            .map(|layer| c.n_ff(layer))
            .find(|ff| !ff.is_multiple_of(FFN_UNIT as usize))
        {
            return Err(PlacementError(format!(
                "a feed-forward width of {ff} is not a multiple of {FFN_UNIT}"
            )));
        }
        // Key heads per unit: the heads whose value columns fill a block of 256.
        let recurrent = (0..c.n_layer()).any(|layer| !c.is_attention(layer));
        let key_unit = (256 / r.head_v_dim.max(1)).max(1) as u32;
        if recurrent
            && (!r.n_k_heads.is_multiple_of(key_unit as usize)
                || !256usize.is_multiple_of(r.head_v_dim))
        {
            return Err(PlacementError(format!(
                "{} key heads of {} values cannot be cut into whole blocks of 256",
                r.n_k_heads, r.head_v_dim
            )));
        }
        // A device's share of the output projection's columns is its KV heads' query heads.
        let per_kv = a.n_head / a.n_head_kv.max(1);
        if !(per_kv * a.head_dim).is_multiple_of(256) {
            return Err(PlacementError(format!(
                "attention heads of {} values, {per_kv} to a KV head, are not whole blocks of 256",
                a.head_dim
            )));
        }
        let mut devices: Vec<DevicePlan> = (0..n)
            .map(|i| DevicePlan { blocks: Vec::new(), embedding: i == 0, head: 0..0 })
            .collect();
        let (mut carry_r, mut carry_a, mut carry_f) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        // Past an indexer's dense limit a device's attention blocks read one plan of
        // device-made lists, which takes one number of KV heads (`Part::plan_lists`):
        // where a block has an indexer, the KV heads are cut once, at the nearest head, and
        // every attention block takes that cut.
        let sparse =
            c.layers.iter().any(|l| matches!(l, LayerKind::Attention { indexer: Some(_) }));
        let mut one_cut: Option<Vec<u32>> = None;
        for layer in 0..c.n_layer() {
            // A half with a share of its own is cut at the nearest unit:
            // nothing is carried, because the next half's share is not this
            // one's.
            let (of_mixer, of_ffn) = match halves {
                Some(halves) => {
                    for carry in [&mut carry_r, &mut carry_a, &mut carry_f] {
                        carry.fill(0.0);
                    }
                    (check_shares(&halves.mixer[layer])?, check_shares(&halves.ffn[layer])?)
                }
                None => (cumulative.clone(), cumulative.clone()),
            };
            let heads: Vec<u32> = if c.is_attention(layer) {
                let of = of_attention.as_ref().unwrap_or(&of_mixer);
                match sparse {
                    true => one_cut
                        .get_or_insert_with(|| cuts(a.n_head_kv as u32, of, &mut vec![0.0; n]))
                        .clone(),
                    false => cuts(a.n_head_kv as u32, of, &mut carry_a),
                }
            } else {
                cuts(r.n_k_heads as u32 / key_unit, &of_mixer, &mut carry_r)
                    .into_iter()
                    .map(|u| u * key_unit)
                    .collect()
            };
            let ffn = cuts(c.n_ff(layer) as u32 / FFN_UNIT, &of_ffn, &mut carry_f);
            for (i, device) in devices.iter_mut().enumerate() {
                device.blocks.push(Some(BlockSlice {
                    heads: heads[i]..heads[i + 1],
                    ffn: ffn[i] * FFN_UNIT..ffn[i + 1] * FFN_UNIT,
                }));
            }
        }
        let head = cuts(c.n_vocab as u32, &cumulative, &mut vec![0.0; n]);
        for (i, device) in devices.iter_mut().enumerate() {
            device.head = head[i]..head[i + 1];
        }
        Ok(Self { split: Split::Tensor, devices, draft: None })
    }

    /// A layer split: device `i` holds a range of whole blocks with about
    /// `shares[i]` of the weights' bytes, the head counted for the last
    /// device (the embedding table lies in host memory). Every device holds a
    /// block at least, however small its share is or however much of the
    /// weights the head is (two fifths of Qwen3.5-0.8B's).
    pub fn layer(c: &Shape, w: &Tensors<'_>, shares: &[f64]) -> Result<Self, PlacementError> {
        let cumulative = check_shares(shares)?;
        let n = shares.len();
        if n == 1 {
            return Ok(Self::single(c));
        }
        let head = matrix_bytes(w.head());
        let blocks: Vec<u64> = (0..c.n_layer()).map(|l| block_bytes(w, l)).collect();
        let total = (head + blocks.iter().sum::<u64>()) as f64;
        let single = Self::single(c);
        let full = &single.devices[0].blocks;
        let mut devices: Vec<DevicePlan> = (0..n)
            .map(|i| DevicePlan {
                blocks: vec![None; c.n_layer()],
                embedding: i == 0,
                head: if i + 1 == n { 0..c.n_vocab as u32 } else { 0..0 },
            })
            .collect();
        if n > c.n_layer() {
            return Err(PlacementError(format!(
                "{n} devices for the {} blocks of the model leave a device without a block",
                c.n_layer()
            )));
        }
        for (layer, device) in blocks_of(&blocks, &cumulative, total).into_iter().enumerate() {
            devices[device].blocks[layer] = full[layer].clone();
        }
        Ok(Self { split: Split::Layer, devices, draft: None })
    }

    /// The same placement with the model's MTP block (its next-token
    /// prediction block, from the model file or a file of its own) as a
    /// drafter. `vocabulary` lists the tokens it may propose (in any order,
    /// each once); without it, it proposes the tokens whose rows of the head
    /// are on its device (all of them unless the head is cut by a tensor
    /// split).
    pub fn with_mtp(self, c: &Shape, vocabulary: Option<&[u32]>) -> Result<Self, PlacementError> {
        self.with_head_view(c, vocabulary, true)
    }

    /// The draft head (the head view, `blocks/head.rs`) on the device with the
    /// first rows of the output head, for the MTP block (`mtp`) or for a
    /// drafter from a file of its own only: see [`Placement::with_mtp`].
    pub fn with_head_view(
        mut self,
        c: &Shape,
        vocabulary: Option<&[u32]>,
        mtp: bool,
    ) -> Result<Self, PlacementError> {
        let device =
            self.devices.iter().position(|d| d.head.start == 0 && !d.head.is_empty()).ok_or_else(
                || PlacementError("no device holds the first rows of the head".into()),
            )?;
        let on_device = self.devices[device].head.clone();
        let view =
            HeadView::new(c.n_vocab as u32, on_device.end, vocabulary).map_err(PlacementError)?;
        let (head_order, head_rows) = (view.order, view.rows);
        self.draft = Some(DraftPlan { device, head_order, head_rows, mtp });
        Ok(self)
    }

    /// Of the taps of a DFlash drafter, which reads the residual before the model's layers
    /// `layers` (in their order), those each device before the drafter's gives under a layer
    /// split: the numbers of the taps, per device. Empty where the drafter's device holds every
    /// layer or a share of each.
    pub fn taps_before(&self, layers: &[usize]) -> Vec<Vec<usize>> {
        let Some(draft) = self.draft.as_ref().filter(|_| self.split == Split::Layer) else {
            return Vec::new();
        };
        let holds = |d: &DevicePlan, layer: usize| d.blocks.get(layer).is_some_and(Option::is_some);
        (self.devices[..draft.device].iter())
            .map(|d| (0..layers.len()).filter(|tap| holds(d, layers[*tap])).collect())
            .collect()
    }

    /// The draft plan when the next-token-prediction block drafts.
    pub fn mtp(&self) -> Option<&DraftPlan> {
        self.draft.as_ref().filter(|d| d.mtp)
    }

    /// The token of row `row` of the output head.
    pub fn head_token(&self, row: u32) -> u32 {
        match self.draft.as_ref().and_then(|d| d.head_order.as_ref()) {
            Some(order) => order[row as usize],
            None => row,
        }
    }

    /// The number of devices.
    pub fn n_devices(&self) -> usize {
        self.devices.len()
    }

    /// The rows of the token embedding table that lie on the device that
    /// embeds: those of the tokens the MTP block can pick, none without a
    /// MTP block. The device gets the other rows from the host.
    pub fn kept_rows(&self) -> u32 {
        self.mtp().map_or(0, |d| d.head_rows)
    }

    /// Whether the host stages rows of the table for the steps: the device
    /// that embeds keeps the rows of fewer than all tokens.
    pub fn stages_rows(&self, c: &Shape) -> bool {
        self.kept_rows() < c.n_vocab as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_follow_the_share_and_carry_the_rounding() {
        // Four KV heads at 0.625: 2.5 heads, so the blocks alternate 3 and 2.
        let mut carry = vec![0.0; 2];
        let got: Vec<u32> = (0..8).map(|_| cuts(4, &[0.625, 1.0], &mut carry)[1]).collect();
        assert_eq!(got.iter().sum::<u32>(), 20);
        assert!(got.iter().all(|&h| h == 2 || h == 3), "{got:?}");
        // An exact share has no error to carry.
        let mut carry = vec![0.0; 2];
        assert_eq!(cuts(8, &[0.625, 1.0], &mut carry), vec![0, 5, 8]);
        assert_eq!(carry[0], 0.0);
    }

    #[test]
    fn three_devices_get_ordered_cuts_that_cover_everything() {
        let mut carry = vec![0.0; 3];
        for _ in 0..16 {
            let c = cuts(68, &[0.5, 0.8, 1.0], &mut carry);
            assert_eq!((c[0], c[3]), (0, 68));
            assert!(c.windows(2).all(|w| w[0] <= w[1]), "{c:?}");
        }
    }

    /// The shape of Qwen3.8-27B: 64 blocks, every fourth with attention of 4
    /// KV heads, recurrent blocks of 16 key heads.
    fn config_27b() -> Shape {
        use crate::pipeline::shape::{
            Attention, FeedForward, LayerKind, Recurrent, Rope, StreamMix,
        };
        let kind = |layer: usize| match (layer + 1).is_multiple_of(4) {
            true => LayerKind::Attention { indexer: None },
            false => LayerKind::Recurrent,
        };
        Shape {
            layers: (0..64).map(kind).collect(),
            n_embd: 5120,
            n_stream: 1,
            stream_mix: StreamMix::NONE,
            ff: vec![FeedForward::swiglu(17408); 64],
            lookup: None,
            n_vocab: 248_320,
            n_ctx: 262_144,
            default_context: None,
            rms_eps: 1e-6,
            n_nextn: 1,
            attention: Attention {
                n_head: 24,
                n_head_kv: 4,
                head_dim: 256,
                rope: Rope {
                    dim: 64,
                    normal: false,
                    sections: [11, 11, 10, 0],
                    freq_base: 1e7,
                    yarn: None,
                },
            },
            recurrent: Recurrent {
                conv_kernel: 4,
                n_k_heads: 16,
                n_v_heads: 48,
                head_k_dim: 128,
                head_v_dim: 128,
                updates: 1,
                key_eps: 1e-6,
                norm: ares_gpu::GatedNorm::behind(ares_gpu::OutputGate::Silu),
            },
            windows: Vec::new(),
            rotary: Vec::new(),
            post_norm_eps: 0.0,
            embedding_norm: false,
            logit_scale: None,
            logit_softcap: None,
        }
    }

    /// Per device: the KV heads of all attention blocks, the key heads of all
    /// recurrent blocks, the inner rows of all feed-forward parts.
    fn held(c: &Shape, p: &Placement) -> Vec<(u32, u32, u32)> {
        p.devices
            .iter()
            .map(|d| {
                let mut sums = (0, 0, 0);
                for (layer, slice) in d.blocks.iter().enumerate() {
                    let slice = slice.as_ref().unwrap();
                    if c.is_attention(layer) {
                        sums.0 += slice.heads.len() as u32;
                    } else {
                        sums.1 += slice.heads.len() as u32;
                    }
                    sums.2 += slice.ffn.len() as u32;
                }
                sums
            })
            .collect()
    }

    #[test]
    fn attention_heads_follow_their_own_shares_and_the_rest_does_not() {
        let c = config_27b();
        let plain = Placement::tensor(&c, &[0.625, 0.375]).unwrap();
        let split = Placement::tensor_with_attention(&c, &[0.625, 0.375], &[1.0, 3.0]).unwrap();
        let (plain_held, split_held) = (held(&c, &plain), held(&c, &split));
        // 16 attention blocks of 4 KV heads: a quarter is one head of each.
        assert_eq!((split_held[0].0, split_held[1].0), (16, 48));
        for (layer, slice) in split.devices[0].blocks.iter().enumerate() {
            if c.is_attention(layer) {
                assert_eq!(slice.as_ref().unwrap().heads, 0..1, "block {layer}");
            }
        }
        // The recurrent blocks, the feed-forward parts and the head are where
        // the plain split has them.
        for i in 0..2 {
            assert_eq!(
                (split_held[i].1, split_held[i].2),
                (plain_held[i].1, plain_held[i].2),
                "device {i}"
            );
            assert_eq!(split.devices[i].head, plain.devices[i].head);
        }
        assert_eq!(plain_held[0].0, 40, "the plain split gives 2.5 heads a block");
        assert_eq!(split.split, Split::Tensor);
    }

    #[test]
    fn attention_shares_carry_their_rounding_over_the_blocks() {
        let c = config_27b();
        for (share, want) in [(0.3, 19.2), (0.1, 6.4), (0.55, 35.2), (0.9, 57.6)] {
            let p = Placement::tensor_with_attention(&c, &[0.625, 0.375], &[share, 1.0 - share])
                .unwrap();
            let got = held(&c, &p)[0].0;
            assert!((f64::from(got) - want).abs() <= 1.0, "{share}: {got} heads, {want} wanted");
            // Every block is cut at whole heads and covers all of them.
            for layer in (0..c.n_layer()).filter(|l| c.is_attention(*l)) {
                let (a, b) = (
                    p.devices[0].blocks[layer].clone().unwrap().heads,
                    p.devices[1].blocks[layer].clone().unwrap().heads,
                );
                assert_eq!((a.start, a.end, b.end), (0, b.start, 4), "block {layer}");
            }
        }
    }

    #[test]
    fn attention_blocks_with_an_indexer_give_a_device_the_same_heads_in_each() {
        // Qwen4's shape: the 27B's with an indexer in every attention block, whose device-made
        // lists take one number of KV heads a device. The shares the load measured on the two
        // cards here (0.584 of 4 heads: 2.3) and an attention share of 0.625 (2.5).
        use crate::pipeline::shape::{CellScore, Indexer, QueryNorm};
        use ares_gpu::IndexNorm;
        let mut c = config_27b();
        let indexer = Indexer {
            n_head: 16,
            key_dim: 256,
            block: 4,
            top_k: 2048,
            score: CellScore::Sum,
            norm: IndexNorm::Rms(1e-6),
            query_norm: QueryNorm::Heads,
        };
        for kind in c.layers.iter_mut() {
            if let LayerKind::Attention { indexer: at } = kind {
                *at = Some(indexer);
            }
        }
        let placements = [
            Placement::tensor(&c, &[0.584, 0.416]).unwrap(),
            Placement::tensor(&c, &[0.625, 0.375]).unwrap(),
            Placement::tensor_with_attention(&c, &[0.584, 0.416], &[0.625, 0.375]).unwrap(),
            Placement::tensor(&c, &[0.5, 0.3, 0.2]).unwrap(),
        ];
        for p in &placements {
            for device in &p.devices {
                let heads: Vec<Range<u32>> = (0..c.n_layer())
                    .filter(|l| c.is_attention(*l))
                    .map(|l| device.blocks[l].clone().unwrap().heads)
                    .collect();
                assert!(heads.windows(2).all(|w| w[0] == w[1]), "{heads:?}");
            }
            let last = p.devices.last().unwrap().blocks[3].clone().unwrap().heads;
            assert_eq!(last.end, 4, "every block's heads are covered");
        }
        assert_eq!(held(&c, &placements[0])[0].0, 32, "2 heads of each of 16 blocks");
        // The recurrent blocks still carry their rounding.
        assert_eq!(
            held(&c, &placements[0])[0].1,
            held(&config_27b(), &Placement::tensor(&config_27b(), &[0.584, 0.416]).unwrap())[0].1
        );
    }

    #[test]
    fn whole_blocks_follow_the_shares_and_every_device_holds_one() {
        let of = |blocks: &[u64], shares: &[f64], head: u64| {
            let total = (head + blocks.iter().sum::<u64>()) as f64;
            blocks_of(blocks, &check_shares(shares).unwrap(), total)
        };
        assert_eq!(of(&[10; 6], &[0.5, 0.5], 0), [0, 0, 0, 1, 1, 1]);
        assert_eq!(of(&[10; 6], &[2.0, 1.0], 0), [0, 0, 0, 0, 1, 1]);
        // A head as large as two fifths of the weights fills the last device's share: it holds
        // a block all the same (Qwen3.5-0.8B over two cards).
        assert_eq!(of(&[10; 6], &[0.6, 0.4], 40), [0, 0, 0, 0, 0, 1]);
        // So does a device with a small share in the middle or at the front.
        assert_eq!(of(&[10; 6], &[0.5, 0.01, 0.49], 0), [0, 0, 0, 1, 2, 2]);
        assert_eq!(of(&[10; 6], &[0.01, 0.99], 0), [0, 1, 1, 1, 1, 1]);
        assert_eq!(of(&[10; 3], &[0.98, 0.01, 0.01], 0), [0, 1, 2]);
    }

    #[test]
    fn under_a_layer_split_the_devices_before_the_drafter_give_the_taps_of_their_layers() {
        let c = config_27b();
        // Three devices of 24, 24 and 16 whole blocks, the head on the last.
        let full = Placement::single(&c).devices.remove(0);
        let bounds = [0, 24, 48, 64];
        let devices = (0..3)
            .map(|i| DevicePlan {
                blocks: (full.blocks.iter().enumerate())
                    .map(|(l, b)| b.clone().filter(|_| (bounds[i]..bounds[i + 1]).contains(&l)))
                    .collect(),
                embedding: i == 0,
                head: if i == 2 { 0..c.n_vocab as u32 } else { 0..0 },
            })
            .collect();
        let split = Placement { split: Split::Layer, devices, draft: None };
        let layers = [2, 23, 24, 50, 61];
        assert_eq!(split.taps_before(&layers), Vec::<Vec<usize>>::new(), "nothing drafts");
        // The drafter is with the first rows of the head: on the last device.
        let split = split.with_head_view(&c, None, false).unwrap();
        assert_eq!(split.draft.as_ref().map(|d| d.device), Some(2));
        assert_eq!(split.taps_before(&layers), vec![vec![0, 1], vec![2]]);
        assert_eq!(split.taps_before(&[50, 61]), vec![Vec::<usize>::new(); 2]);
        // On one device and under a tensor split the drafter reads its own device's residual.
        let single = Placement::single(&c).with_head_view(&c, None, false).unwrap();
        assert!(single.taps_before(&layers).is_empty());
        let tensor = Placement::tensor(&c, &[0.5, 0.5]).unwrap();
        assert!(tensor.with_head_view(&c, None, false).unwrap().taps_before(&layers).is_empty());
    }

    #[test]
    fn an_attention_share_of_nothing_leaves_a_device_without_heads() {
        let c = config_27b();
        let p = Placement::tensor_with_attention(&c, &[0.625, 0.375], &[0.0, 1.0]).unwrap();
        let held = held(&c, &p);
        assert_eq!((held[0].0, held[1].0), (0, 64));
        let opts = crate::dense::Options::default();
        assert_eq!(crate::dense::part::page_bytes(&c, &p, 0, &opts), 0);
        assert!(crate::dense::part::page_bytes(&c, &p, 1, &opts) > 0);
        // Refused: shares for another number of devices, and shares of nothing.
        assert!(Placement::tensor_with_attention(&c, &[0.625, 0.375], &[1.0]).is_err());
        assert!(Placement::tensor_with_attention(&c, &[0.625, 0.375], &[0.0, 0.0]).is_err());
        // One device holds everything, whatever the shares say.
        let one = Placement::tensor_with_attention(&c, &[1.0], &[1.0]).unwrap();
        assert_eq!(one.split, Split::Single);
    }

    #[test]
    fn shares_are_normalised_and_bad_ones_refused() {
        assert_eq!(check_shares(&[5.0, 3.0]).unwrap(), vec![0.625, 1.0]);
        assert!(check_shares(&[]).is_err());
        assert!(check_shares(&[0.0, 0.0]).is_err());
        assert!(check_shares(&[1.0, f64::NAN]).is_err());
    }
}
