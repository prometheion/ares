//! The dense weights of one device: which tensors of the model file it holds
//! and where they are in its arena.
//!
//! All dense weights of a device live in one allocation (the driver rounds
//! every allocation up, and a layer has two dozen tensors), every tensor in
//! the bytes the file stores. Vectors that the reference keeps as `f32` (norm
//! weights, convolution taps) are uploaded as `f32`.
//!
//! What is not here: the routed experts, which live in the slots of the
//! expert store; the n-gram table, whose rows the host fetches per step; and
//! the token embedding, whose rows the host decodes for the tokens of a step.
//!
//! A device that shares its layers with another holds a slice of each
//! ([`LayerShare`]): of a recurrent layer some key heads with the value heads
//! that read them, which are rows of the four projections and columns of the
//! output projection, gathered here into matrices of their own.

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ares_core::{Activation, GgmlType, Ledger};
use ares_gpu::{Arena as DeviceArena, Cuda};
use ares_gpu::{DevicePtr, ExpertShape, ExpertTable, WeightLayout, WeightPtr, WeightRange};
use ares_runtime::ModelError;

use crate::blocks::arena::{self, ALIGN, Ranges, Reader, Source, columns_in, gather};
use crate::blocks::head::runs_of;
use crate::blocks::invalid;
use crate::files::Matrix;
use crate::lora::LoraSet;
use crate::mixture::backend::prelude::*;
use crate::pipeline::Shape;
use crate::pipeline::shape::{Experts, FeedForward};
use crate::pipeline::tensors::{
    Columns, ExpertTensors, FeedForwardTensors, FfnTensors, FixedRead, GateTensors, InboundTensors,
    LayerStreams, LayerTensors, MixerTensors, Projection, RecurrentTensors, StreamMixerTensors,
    StreamsBlockTensors, Tensors,
};
use crate::pipeline::weights::{Arena, LoraEmbed, LoraGroup, NO_LORA};

#[cfg(test)]
mod pinned;

/// What a part is to the residual streams of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The part holds whole layers: the streams, the mixers and everything
    /// the layers compute (one device, or a split by layers).
    Whole,
    /// The part holds the streams, every mixer, the router and the n-gram
    /// block of layers it shares with a worker, and its share of what they
    /// compute.
    Mixer,
    /// The part gets the mixed input of every half block from the mixer and
    /// returns its share of the output. It never sees the streams.
    Worker,
}

/// What a part holds of one layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerShare {
    /// The key heads of a recurrent layer, with the value heads that read
    /// them, or the KV heads of an attention layer, that the part computes.
    /// May be empty.
    pub heads: Range<u32>,
    /// Whether the part computes the shared expert.
    pub shared: bool,
}

impl LayerShare {
    /// The whole of layer `layer`.
    pub fn whole(c: &Shape, layer: usize) -> Self {
        let heads =
            if c.is_attention(layer) { c.attention.n_head_kv } else { c.recurrent.n_k_heads };
        Self { heads: 0..heads as u32, shared: true }
    }
}

/// A matrix on a device, in the file's layout, and the weights of a layer's halves by role
/// (`pipeline/weights.rs`).
pub(crate) use crate::pipeline::weights::{
    AttentionW, FixedReadW, GateW, IndexerW, Mat, MixerW, ProjectionW, RecurrentW, StreamMixerW,
    StreamsW,
};

/// The device part of the n-gram block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NgramW {
    pub key: Mat,
    pub value: Mat,
    /// Offsets of `f32` vectors.
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub taps: u64,
}

/// The shared expert of a layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedW {
    /// The scalar gate as a matrix of one row (F32); `None` for an expert that is added as it is.
    pub inp: Option<Mat>,
    /// What it makes of its products, and its gate matrix where that has one.
    pub activation: Activation,
    pub gate: Option<Mat>,
    pub up: Mat,
    pub down: Mat,
}

/// The projections around experts of a width of their own, and the norm of their sum.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LatentW {
    pub down: Mat,
    /// The norm's weights, an offset of f32 values.
    pub norm: u64,
    pub up: Mat,
}

/// The dense part of a layer's mixture of experts: the router and the shared
/// expert, each where the part has it. The routed experts are in the store's
/// slots.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeW {
    pub shape: ExpertShape,
    /// The router matrix (F32, a row an expert of the values it reads): not on a worker.
    pub router: Option<u64>,
    /// The range of the router's weights, as [`Mat::range`].
    pub router_range: WeightRange,
    /// The bias of the router's choice (`n_experts` f32), where the router has one.
    pub router_bias: Option<u64>,
    /// What stands around experts narrower than the model (`part/latent.rs`).
    pub latent: Option<LatentW>,
    pub shared: Option<SharedW>,
    /// What router and routed experts read in front of the layer's mixer, where they do; otherwise
    /// they read the input of their half.
    pub early: Option<FixedReadW>,
    /// The factors of the routed experts' matrices, a table of an entry an expert
    /// ([`ares_gpu::ExpertTable`]), where the file has them.
    pub factors: Option<u64>,
}

/// The feed-forward part of a layer on a device.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FfnW {
    /// None: the layer is its mixer alone.
    None,
    /// A dense part: the matrices of a shared expert, without experts beside it.
    Dense(SharedW),
    /// The mixture of experts.
    Experts(MoeW),
}

impl FfnW {
    /// The mixture of experts, where the layer has one.
    pub fn moe(&self) -> Option<&MoeW> {
        match self {
            Self::Experts(moe) => Some(moe),
            Self::None | Self::Dense(_) => None,
        }
    }
}

/// One layer of the model on a device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerW {
    /// The layer's number in the model.
    pub layer: usize,
    /// What stands in front of the two halves: not on a worker, and nothing in front of a half that
    /// the layer has not.
    pub mixers: Option<(StreamsW, Option<StreamsW>)>,
    pub core: MixerW,
    pub ffn: FfnW,
    pub ngram: Option<NgramW>,
}

impl LayerW {
    /// The mixers of low rank in front of the layer's halves.
    pub fn stream_mixers(&self) -> impl Iterator<Item = StreamMixerW> {
        let halves = self.mixers.into_iter().flat_map(|(mixer, ffn)| [Some(mixer), ffn]).flatten();
        halves.filter_map(|m| m.low_rank().copied())
    }
}

/// The mixer in front of the output head and the head.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadW {
    pub mixer: StreamsW,
    pub output: Mat,
}

/// What makes the input of the model's MTP block: the norm weights (`f32`
/// offsets) and the projections of the paired token's embedding and of the
/// residual streams.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MtpInW {
    pub norm_embedding: u64,
    pub norm_hidden: u64,
    pub fc_embedding: Mat,
    pub fc_hidden: Mat,
}

/// The offset that marks the one matrix a part reads in another part's arena
/// (the output head, which an MTP block shares with the model).
const BORROWED: u64 = u64::MAX;

/// The ranges of the value heads that read the key heads `keys`, each head
/// `per_head` items wide.
fn value_ranges(c: &Shape, keys: &Range<usize>, per_head: usize) -> Vec<Range<usize>> {
    arena::value_ranges(c.recurrent.n_k_heads, c.recurrent.n_v_heads, keys, per_head)
}

/// The key heads a recurrent layer can be cut at: the fewest whose value
/// columns are whole blocks of the output projection's type.
pub(crate) fn key_head_unit(c: &Shape, r: &RecurrentTensors<'_>) -> usize {
    let (block, head) = (r.out.ty().block_values() as usize, c.recurrent.head_v_dim);
    let mut unit = 1;
    while !(unit * head).is_multiple_of(block) && unit < c.recurrent.n_k_heads {
        unit += 1;
    }
    unit
}

/// The shape of the routed experts `moe`, whose forms and picks are those of `experts`, the
/// model's: the number and the sizes are those of the matrices, as `mtp::block_shape` says them of
/// a draft block.
pub(super) fn expert_shape(moe: &ExpertTensors<'_>, experts: &Experts) -> ExpertShape {
    moe.numbers(experts).shape(moe.router.cols(), moe.up.ty(), moe.down.ty())
}

/// The stream mixers of a layer of a mixture, whose residual has several streams
/// ([`Shape::check_mixture`](crate::pipeline::Shape::check_mixture)).
pub(super) fn streams_of<'a, 'g>(w: &'a LayerTensors<'g>) -> &'a LayerStreams<'g> {
    w.streams.as_ref().expect("a residual of several streams has mixers in every layer")
}

/// The stream mixer in front of the head of a mixture.
pub(super) fn head_mixer_of<'a, 'g>(w: &'a Tensors<'g>) -> &'a StreamMixerTensors<'g> {
    w.head_mixer.as_ref().expect("a residual of several streams has a mixer in front of the head")
}

/// An arena being laid out: what goes where (`pipeline/weights.rs`), every matrix in the
/// bytes the file stores.
#[derive(Default)]
struct Layout<'g> {
    arena: Arena<'g>,
}

impl<'g> Layout<'g> {
    fn push(&mut self, source: Source<'g>) -> u64 {
        self.arena.push(source)
    }

    fn floats(&mut self, values: &[f32]) -> u64 {
        self.arena.floats(values)
    }

    fn matrix(&mut self, m: &Matrix<'g>) -> Mat {
        self.arena.whole(m)
    }

    /// Rows `rows` of `m`, range after range, as a matrix of their own.
    fn rows(&mut self, m: &Matrix<'g>, rows: Vec<Range<usize>>) -> Mat {
        self.arena.rows(m, rows, WeightLayout::File)
    }

    /// Columns `columns` of every row of `m` as a matrix of their own.
    fn columns(&mut self, m: &Matrix<'g>, columns: Vec<Range<usize>>) -> Result<Mat, ModelError> {
        columns_in(m, &columns)?;
        Ok(self.arena.columns(m, columns, WeightLayout::File))
    }

    /// The key heads `heads` of a recurrent layer with their value heads: a
    /// narrower layer of the same kind.
    fn recurrent(
        &mut self,
        c: &Shape,
        r: &RecurrentTensors<'g>,
        heads: Range<usize>,
    ) -> Result<RecurrentW, ModelError> {
        let rc = &c.recurrent;
        let whole = heads == (0..rc.n_k_heads);
        let values = value_ranges(c, &heads, rc.head_v_dim);
        let per_head = value_ranges(c, &heads, 1);
        let channels = rc.channels(&heads);
        let k = rc.conv_kernel;
        let taps: Vec<f32> =
            channels.iter().flat_map(|r| r.start * k..r.end * k).map(|i| r.conv[i]).collect();
        let mut part = |m: &Matrix<'g>, rows: Vec<Range<usize>>| match whole {
            true => self.matrix(m),
            false => self.rows(m, rows),
        };
        let qkv = match &r.qkv {
            Projection::One(qkv) => ProjectionW::One(part(qkv, channels)),
            Projection::Apart([q, k, v]) => {
                let [of_q, of_k, of_v] = rc.projected(&heads);
                ProjectionW::Apart([part(q, of_q), part(k, of_k), part(v, of_v)])
            }
        };
        let norm = match r.norm_heads(c) {
            1 => r.norm.clone(),
            _ => gather(&r.norm, &values),
        };
        Ok(RecurrentW {
            shape: rc.kernel_shape(heads.len()),
            qkv,
            z: if whole { self.matrix(&r.gate) } else { self.rows(&r.gate, values.clone()) },
            alpha: if whole {
                self.matrix(&r.alpha)
            } else {
                self.rows(&r.alpha, per_head.clone())
            },
            beta: if whole { self.matrix(&r.beta) } else { self.rows(&r.beta, rc.betas(&heads)) },
            out: if whole { self.matrix(&r.out) } else { self.columns(&r.out, values)? },
            taps: self.floats(&taps),
            dt_bias: self.floats(&gather(&r.dt_bias, &per_head)),
            ssm_a: self.floats(&gather(&r.a, &per_head)),
            norm_heads: (norm.len() / rc.head_v_dim) as u32,
            ssm_norm: self.floats(&norm),
        })
    }

    /// A matrix of a stream mixer or of the n-gram block: these multiply the `f32` values a
    /// kernel wrote, unquantized ([`Part::exact_product`](super::part::Part), the fused read),
    /// in any weight type and in the bytes the file stores.
    fn exact_matrix(&mut self, m: &Matrix<'g>) -> Mat {
        self.matrix(m)
    }

    fn mixer(&mut self, m: &StreamMixerTensors<'g>) -> StreamsW {
        match m {
            StreamMixerTensors::LowRank(m) => StreamsW::LowRank(StreamMixerW {
                norm: self.floats(&m.norm),
                down: self.exact_matrix(&m.down),
                up: self.exact_matrix(&m.up),
                inject: m.inject.as_ref().map(|i| self.exact_matrix(i)),
            }),
            StreamMixerTensors::Fixed(m) => {
                let read = self.fixed_read(&m.read);
                let write = [m.keep.as_slice(), &m.write].concat();
                StreamsW::Fixed(read, (!write.is_empty()).then(|| self.floats(&write)))
            }
        }
    }

    fn fixed_read(&mut self, r: &FixedRead) -> FixedReadW {
        FixedReadW { read: self.floats(&r.read), norm: self.floats(&r.norm) }
    }

    fn layer(
        &mut self,
        c: &Shape,
        layer: usize,
        w: &LayerTensors<'g>,
        role: Role,
        share: &LayerShare,
    ) -> Result<LayerW, ModelError> {
        let name = |what: &str| format!("blk.{layer}.{what}");
        let streams = role != Role::Worker;
        let mixers = if streams {
            let LayerStreams { mixer, ffn, .. } = streams_of(w);
            Some((self.mixer(mixer), ffn.as_ref().map(|ffn| self.mixer(ffn))))
        } else {
            None
        };
        let heads = share.heads.start as usize..share.heads.end as usize;
        let core = match &w.mixer {
            _ if heads.is_empty() => MixerW::Empty,
            MixerTensors::Recurrent(r) => {
                let unit = key_head_unit(c, r);
                if heads.end > c.recurrent.n_k_heads
                    || !heads.start.is_multiple_of(unit)
                    || !heads.end.is_multiple_of(unit)
                {
                    return Err(invalid(format!(
                        "{}: the key heads {heads:?} of {} are not whole units of {unit}",
                        name("attn_qkv"),
                        c.recurrent.n_k_heads
                    )));
                }
                MixerW::Recurrent(self.recurrent(c, r, heads)?)
            }
            MixerTensors::Attention(_) if heads != (0..c.attention.n_head_kv) => {
                return Err(invalid(format!(
                    "{}: the KV heads {heads:?} of {}; an attention layer is not cut between \
                     devices yet",
                    name("attn_q"),
                    c.attention.n_head_kv
                )));
            }
            MixerTensors::Attention(a) => {
                // In this order: the arena lays the norms out as they come.
                let (q, k, v, out) =
                    (self.matrix(&a.q), self.matrix(&a.k), self.matrix(&a.v), self.matrix(&a.out));
                let gate = match &a.gate {
                    GateTensors::InQuery => GateW::InQuery,
                    GateTensors::Own(gate) => GateW::Own(self.matrix(gate)),
                    GateTensors::None => GateW::None,
                };
                let ix = a.indexer.as_ref();
                let ix = ix.map(|ix| (self.matrix(&ix.q), self.matrix(&ix.k), ix));
                let q_norm = a.q_norm.as_ref().map(|norm| self.floats(norm));
                let k_norm = a.k_norm.as_ref().map(|norm| self.floats(norm));
                let indexer = match ix {
                    None => None,
                    Some((q, k, ix)) => {
                        let described = ix.checked(c, layer).map_err(invalid)?;
                        Some(IndexerW {
                            q,
                            k,
                            q_norm: self.floats(&ix.q_norm.values()),
                            k_norm: self.floats(&ix.k_norm.values()),
                            weights: ix.weights.as_ref().map(|weights| self.matrix(weights)),
                            query_norm: described.query_norm,
                        })
                    }
                };
                let ac = &c.attention;
                MixerW::Attention(AttentionW {
                    n_head: ac.n_head as u32,
                    n_kv: ac.n_head_kv as u32,
                    q,
                    gate,
                    k,
                    v,
                    out,
                    q_norm,
                    k_norm,
                    rope: c.rotates(layer),
                    normal_rope: ac.rope.normal,
                    indexer,
                })
            }
        };
        let ffn = match &w.ffn {
            FeedForwardTensors::None => FfnW::None,
            FeedForwardTensors::Dense(ffn) => {
                let FeedForward::Dense { activation, .. } = c.ff[layer] else {
                    return Err(invalid(format!("{}: no dense part is described", name("ffn_up"))));
                };
                FfnW::Dense(self.part(ffn, activation, None))
            }
            FeedForwardTensors::Experts(moe) => {
                let mut moe = self.moe(c, &name("ffn_*_exps"), moe, streams, share.shared)?;
                let early = w.streams.as_ref().filter(|_| streams).and_then(|s| s.routed.as_ref());
                moe.early = early.map(|read| self.fixed_read(read));
                FfnW::Experts(moe)
            }
        };
        let ngram = w.lookup.as_ref().filter(|_| streams).map(|g| NgramW {
            key: self.exact_matrix(&g.key),
            value: self.exact_matrix(&g.value),
            norm_key: self.floats(&g.norm_key),
            norm_query: self.floats(&g.norm_query),
            norm_conv: self.floats(&g.norm_conv),
            taps: self.floats(&g.conv),
        });
        Ok(LayerW { layer, mixers, core, ffn, ngram })
    }

    /// A shared expert or a dense part, whose scalar gate is `inp`.
    fn part(&mut self, ffn: &FfnTensors<'g>, activation: Activation, inp: Option<Mat>) -> SharedW {
        SharedW {
            inp,
            activation,
            gate: ffn.gate.as_ref().map(|gate| self.matrix(gate)),
            up: self.matrix(&ffn.up),
            down: self.matrix(&ffn.down),
        }
    }

    /// The mixture of experts `moe` of a layer, whose experts are named `experts` in an error: on
    /// a part with the `streams` its router and what stands around narrow experts, with `shared`
    /// the shared expert.
    fn moe(
        &mut self,
        c: &Shape,
        experts: &str,
        moe: &ExpertTensors<'g>,
        streams: bool,
        shared: bool,
    ) -> Result<MoeW, ModelError> {
        if let Some(gate) = moe.gate.as_ref().filter(|gate| gate.ty() != moe.up.ty()) {
            return Err(invalid(format!(
                "{}: gate is {} and up is {}; the expert kernels take one type for both",
                experts,
                gate.ty(),
                moe.up.ty()
            )));
        }
        let shape = expert_shape(moe, &c.experts());
        shape.check()?;
        let mut router_range =
            if streams { self.arena.range(&moe.router) } else { WeightRange::Any };
        let router = match moe.router.ty() {
            _ if !streams => None,
            GgmlType::F32 => Some(self.push(Source::Bytes(moe.router.bytes()))),
            // The router kernels (the decode step's, the prediction's, the wide step's) multiply
            // f32 rows: a router in another type (the MTP block's file has BF16; quantizers
            // keep it F32 as a rule) is decoded once, here, at four bytes a weight.
            _ => {
                let (rows, cols) = (moe.router.rows(), moe.router.cols());
                let mut values = vec![0.0f32; rows * cols];
                for (row, out) in values.chunks_exact_mut(cols).enumerate() {
                    moe.router.decode_row(row, out);
                }
                if self.arena.ranges.is_some() {
                    let largest = values.iter().fold(0.0f32, |m, v| {
                        if v.is_nan() { f32::INFINITY } else { m.max(v.abs()) }
                    });
                    router_range = WeightRange::of_largest(largest);
                }
                Some(self.floats(&values))
            }
        };
        let shared = shared.then(|| {
            let inp = moe.shared.scale.as_ref().map(|scale| {
                let largest = scale.iter().fold(0.0f32, |m, v| {
                    // A value that is not a number counts as beyond every range.
                    if v.is_nan() { f32::INFINITY } else { m.max(v.abs()) }
                });
                Mat {
                    ty: GgmlType::F32,
                    n_in: c.n_embd as u32,
                    n_out: 1,
                    at: self.floats(scale),
                    layout: WeightLayout::File,
                    range: WeightRange::of_largest(largest),
                    factor: 1.0,
                    lora: NO_LORA,
                }
            });
            self.part(&moe.shared.ffn, c.experts().shared_activation, inp)
        });
        let bias = moe.router_bias.as_ref().filter(|_| streams);
        let router_bias = bias.map(|bias| self.floats(bias));
        let latent = moe.latent.as_ref().map(|latent| LatentW {
            down: self.matrix(&latent.down),
            norm: self.floats(&latent.norm),
            up: self.matrix(&latent.up),
        });
        let factors = moe.factors().map(|table| self.floats(table.as_flattened()));
        let early = None;
        Ok(MoeW { shape, router, router_range, router_bias, latent, shared, early, factors })
    }

    /// The final mixer and the head, its rows in the order of a head view
    /// when one orders them (`blocks/head.rs`).
    fn head(&mut self, w: &Tensors<'g>, order: Option<&[u32]>) -> HeadW {
        HeadW {
            mixer: self.mixer(head_mixer_of(w)),
            output: match order {
                Some(order) => self.rows(w.head(), runs_of(order)),
                None => self.matrix(w.head()),
            },
        }
    }

    /// The one layer of an MTP block, its own mixer in front of the head and its input.
    fn block(
        &mut self,
        c: &Shape,
        w: &StreamsBlockTensors<'g>,
    ) -> Result<(LayerW, StreamsW, MtpInW), ModelError> {
        let layer = self.layer(c, 0, &w.layer, Role::Whole, &LayerShare::whole(c, 0))?;
        Ok((layer, self.mixer(&w.output_mixer), self.mtp_in(&w.inbound)?))
    }

    fn mtp_in(&mut self, w: &InboundTensors<'g>) -> Result<MtpInW, ModelError> {
        Ok(MtpInW {
            norm_embedding: self.floats(&w.norm_embedding),
            norm_hidden: self.floats(&w.norm_hidden),
            fc_embedding: self.projection(&w.fc_embedding)?,
            fc_hidden: self.projection(&w.fc_hidden)?,
        })
    }

    /// One of an MTP block's input projections: the matrix, or its columns
    /// when it shares its rows with the other one.
    fn projection(&mut self, p: &Columns<'g>) -> Result<Mat, ModelError> {
        if p.columns.len() == p.matrix.cols() {
            return Ok(self.matrix(&p.matrix));
        }
        self.columns(&p.matrix, vec![p.columns.clone()])
    }
}

/// Bytes of what a part of `role` holds of layer `layer` in an arena, with the `lora` adapters'
/// pairs of its matrices (and, in layer 0 of a part that is not a worker, the embedding's).
pub(crate) fn layer_bytes(
    c: &Shape,
    w: &Tensors<'_>,
    lora: Option<&Arc<LoraSet>>,
    layer: usize,
    role: Role,
    share: &LayerShare,
) -> Result<u64, ModelError> {
    let mut layout = Layout { arena: Arena::sizing(lora.cloned()) };
    layout.layer(c, layer, &w.layers[layer], role, share)?;
    if layer == 0 && role != Role::Worker {
        layout.arena.lora_embedding();
    }
    Ok(layout.arena.len.next_multiple_of(ALIGN))
}

/// Bytes of the final mixer and the output head in an arena, with the `lora` adapters' pairs of
/// the head.
pub(crate) fn head_bytes(w: &Tensors<'_>, lora: Option<&Arc<LoraSet>>) -> u64 {
    let mut layout = Layout { arena: Arena::sizing(lora.cloned()) };
    layout.head(w, None);
    layout.arena.len.next_multiple_of(ALIGN)
}

/// Bytes of the dense weights of the MTP block `w` in an arena of its own
/// ([`DeviceWeights::load_block`]); `c` is the block as a model of one layer.
pub(crate) fn block_bytes(c: &Shape, w: &StreamsBlockTensors<'_>) -> Result<u64, ModelError> {
    let mut layout = Layout { arena: Arena::sizing(None) };
    layout.block(c, w)?;
    Ok(layout.arena.bytes())
}

impl Layout<'_> {
    /// The device memory of the arena laid out, `len` bytes, cut where its tensors begin.
    fn allocate<B: MixtureGpu>(
        &self,
        device: &B::Device,
        len: u64,
    ) -> Result<DeviceArena<B>, ModelError> {
        let starts: Vec<u64> = self.arena.items.iter().map(|item| item.at).collect();
        Ok(DeviceArena::new(device, len, &starts)?)
    }
}

/// The dense weights of one device.
#[derive(Debug)]
pub(crate) struct DeviceWeights<B: MixtureGpu = Cuda> {
    /// The arena, in buffers cut where tensors begin as [`DeviceArena`] does on every
    /// backend (one buffer on CUDA, whose buffers have no limit below its memory).
    arena: DeviceArena<B>,
    pub layers: Vec<LayerW>,
    pub head: Option<HeadW>,
    /// The input projections of an MTP block; `None` for a part of the model.
    pub mtp_in: Option<MtpInW>,
    /// Where the matrix at [`BORROWED`] is: in the arena of another part on
    /// the same device, which outlives this one.
    borrowed: DevicePtr,
    upload: Duration,
    /// The LoRA entries of each matrix, indexed by `Mat::lora`.
    pub lora_groups: Vec<LoraGroup>,
    /// The embedding table's LoRA pairs.
    pub lora_embed: Vec<LoraEmbed>,
    /// Which `(adapter, tensor)` pairs this device bound.
    pub lora_bound: Vec<(u32, String)>,
    /// Number of adapters the model was loaded with.
    pub lora_adapters: u32,
}

impl<B: MixtureGpu> DeviceWeights<B> {
    /// The mixtures of experts of the layers that have one, in their order.
    pub fn moes(&self) -> impl Iterator<Item = &MoeW> {
        self.layers.iter().filter_map(|layer| layer.ffn.moe())
    }

    /// The address of offset `at` of the arena.
    pub fn at(&self, at: u64) -> DevicePtr {
        self.arena.ptr(at)
    }

    /// The table at `at` of the experts of `moe` as the experts' kernels take it.
    pub fn experts(&self, moe: &MoeW, at: DevicePtr) -> ExpertTable {
        ExpertTable { at, factors: moe.factors.map_or(DevicePtr::NULL, |f| self.at(f)) }
    }

    /// A matrix as the products take it: its address and its factor.
    pub fn mat(&self, m: &Mat) -> WeightPtr {
        let at = if m.at == BORROWED { self.borrowed } else { self.at(m.at) };
        WeightPtr { at, factor: m.factor }
    }

    /// The output head and where it is on the device, for an MTP block on
    /// the same device to read it. `None` for a part without the head.
    pub fn output(&self) -> Option<(Mat, DevicePtr)> {
        self.head.map(|head| (head.output, self.mat(&head.output).at))
    }

    /// Bytes of the arena.
    pub fn bytes(&self) -> u64 {
        self.arena.len()
    }

    /// How long the upload took, the reads of the file included.
    pub fn upload_time(&self) -> Duration {
        self.upload
    }

    /// Lays out and uploads what a part of `role` holds of the layers from
    /// `first` on (`shares` says what of each), and the final mixer and the
    /// output head when `head` is set (its rows in `order` when a head view
    /// orders them), after reserving them in the ledger under the architecture's `name`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        name: &str,
        device: &B::Device,
        ledger: &mut Ledger,
        c: &Shape,
        w: &Tensors<'_>,
        role: Role,
        first: usize,
        shares: &[LayerShare],
        head: bool,
        order: Option<&[u32]>,
        lora: Option<Arc<LoraSet>>,
    ) -> Result<Self, ModelError> {
        let mut layout = Layout { arena: Arena::with_ranges(Ranges::default(), lora.clone()) };
        let on_device = shares
            .iter()
            .enumerate()
            .map(|(i, share)| layout.layer(c, first + i, &w.layers[first + i], role, share))
            .collect::<Result<Vec<_>, _>>()?;
        let head = head.then(|| layout.head(w, order));
        // Only the part that gathers the embedding table from the host reads its LoRA pair.
        let lora_embed = if first == 0 && role != Role::Worker {
            layout.arena.lora_embedding()
        } else {
            Vec::new()
        };
        let lora_groups = std::mem::take(&mut layout.arena.lora_groups);
        let lora_bound: Vec<(u32, String)> =
            layout.arena.lora_bound.drain().map(|(adapter, name)| (adapter as u32, name)).collect();
        let len = layout.arena.bytes();
        ledger.reserve(format!("{name} dense weights"), len)?;
        let arena = layout.allocate::<B>(device, len)?;
        let started = Instant::now();
        let mut reader = Reader::new();
        for item in &layout.arena.items {
            item.source.write(&arena, item.at, &mut reader)?;
        }
        Ok(Self {
            arena,
            layers: on_device,
            head,
            mtp_in: None,
            borrowed: DevicePtr::NULL,
            upload: started.elapsed(),
            lora_groups,
            lora_embed,
            lora_bound,
            lora_adapters: lora.as_ref().map_or(0, |l| l.len()),
        })
    }

    /// Lays out and uploads the dense weights of an MTP block: its one layer
    /// (`c` and `w` describe it as a model of one layer), its input projections
    /// and its own final mixer. Its output head is `output`, the model's, which
    /// is on `device` already.
    pub fn load_block(
        name: &str,
        device: &B::Device,
        ledger: &mut Ledger,
        c: &Shape,
        w: &StreamsBlockTensors<'_>,
        output: (Mat, DevicePtr),
        lora: Option<Arc<LoraSet>>,
    ) -> Result<Self, ModelError> {
        let mut layout = Layout { arena: Arena::with_ranges(Ranges::default(), lora.clone()) };
        let (layer, mixer, mtp_in) = layout.block(c, w)?;
        let lora_embed = layout.arena.lora_embedding();
        let lora_groups = std::mem::take(&mut layout.arena.lora_groups);
        let lora_bound: Vec<(u32, String)> =
            layout.arena.lora_bound.drain().map(|(adapter, name)| (adapter as u32, name)).collect();
        let len = layout.arena.bytes();
        ledger.reserve(format!("{name} MTP block weights"), len)?;
        let arena = layout.allocate::<B>(device, len)?;
        let started = Instant::now();
        let mut reader = Reader::new();
        for item in &layout.arena.items {
            item.source.write(&arena, item.at, &mut reader)?;
        }
        Ok(Self {
            arena,
            layers: vec![layer],
            head: Some(HeadW { mixer, output: Mat { at: BORROWED, lora: NO_LORA, ..output.0 } }),
            mtp_in: Some(mtp_in),
            borrowed: output.1,
            upload: started.elapsed(),
            lora_groups,
            lora_embed,
            lora_bound,
            lora_adapters: lora.as_ref().map_or(0, |l| l.len()),
        })
    }
}
