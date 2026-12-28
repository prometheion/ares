//! The step of a tensor split.
//!
//! Every device holds a slice of each half of a block (the mixer, the
//! feed-forward part) and computes a partial result; the residual stream of
//! every device needs the sum of all partials before the next half can start.
//! A step therefore is a chain of *merges*: one kernel per device that adds
//! the partials to the residual stream and normalises it for the next half
//! (`kernels/layer_merge.cuh`), with the half's own kernels in between.
//!
//! Partials cross the link as f16 (as f32 in the exact mode, which is a
//! reference, or when a test asks for it: [`Options::wire`]), in one of two
//! ways:
//!
//! - **A few rows** (decode, draft windows) are pushed: the merge kernel
//!   writes its rows straight into the other device's memory and waits for
//!   the other's. One launch per half, nothing else between the devices.
//! - **Many rows** (a prompt) go through the slots of the mesh: the partial
//!   is posted, the copy engine carries it, and the merge waits for the
//!   other devices' parcels. A long step is cut into groups of rows, and the
//!   groups take each half one after the other. While a group's partial is on
//!   the link, the device computes the next group, so the link and the
//!   processors work at the same time; the stream only waits when the other
//!   device is behind.
//!
//! The order within a half is: merge of the group (what the half before left
//! of it), the half's kernels for the group, post of its partial. The groups
//! pass a half in row order, which is the order the recurrent state and the
//! K/V rows of a sequence need.

use ares_cuda::partial_wire_bytes;
use ares_gpu::Stream as _;
use ares_gpu::{
    DeviceBuffer as _, DevicePtr, Gpu, Kernels as _, LayerKernels as _, MergeNorm, Precision, Wire,
};
use ares_runtime::ModelError;

use super::graph::{Half, Readers};
use super::{Exchange, Group, Normed, Options, Part, Phase, Prepared, StepEnv, invalid};
use crate::blocks::rows;
use crate::dense::load::BlockW;
use crate::pipeline::weights::NO_LORA;

impl Options {
    /// How partial results cross between the devices of a tensor split: as
    /// f16 where the products round anyway, exactly where they are exact.
    /// Measured on a qwen35 model against the CPU reference, f16 moves the
    /// worst logit of a pick from 3.4e-3 to 5.5e-3 with exact products and
    /// is not visible next to the 1e-2 to 4e-2 of 8-bit activations.
    pub fn wire(&self) -> Wire {
        match self.precision {
            Precision::Fast => self.wire,
            Precision::Exact => Wire::F32,
        }
    }
}

fn paths<'a, B: Gpu>(env: &StepEnv<'a, B>) -> Result<&'a Exchange<'a, B>, ModelError> {
    env.exchange.ok_or_else(|| invalid("a tensor split needs the paths between devices"))
}

impl<B: Gpu> Part<B> {
    /// Enqueues the blocks of a step under a tensor split, from the
    /// embedding to the residual stream the head reads.
    pub(super) fn enqueue_tensor(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let groups = std::mem::take(&mut self.groups);
        let result = self.tensor_step(env, &groups);
        (self.group, self.row_base, self.normed) = (0, 0, Normed::No);
        self.groups = groups;
        result
    }

    /// The step as group `g` of `groups` sees it (the whole step when it is
    /// not cut), and that group made the one being enqueued.
    fn enter<'a>(
        &mut self,
        env: &'a StepEnv<'a, B>,
        groups: &'a [Group],
        g: usize,
    ) -> StepEnv<'a, B> {
        let Some(group) = groups.get(g) else {
            (self.group, self.row_base) = (0, 0);
            return StepEnv {
                trees: env.trees,
                tree_parents: &[],
                stream: env.stream,
                step: env.step,
                dims: env.dims,
                tokens: env.tokens,
                segments: env.segments,
                tables: env.tables,
                pages: env.pages,
                exchange: env.exchange,
                replay: env.replay,
            };
        };
        (self.group, self.row_base) = (g, group.first_row);
        StepEnv {
            trees: env.trees,
            tree_parents: &[],
            stream: env.stream,
            step: self.group_records.ptr().offset(group.record),
            dims: group.dims,
            tokens: &env.tokens[group.first_row as usize..][..group.dims.n_rows as usize],
            segments: &group.segments,
            tables: env.tables,
            pages: env.pages,
            exchange: env.exchange,
            replay: env.replay,
        }
    }

    fn tensor_step(&mut self, env: &StepEnv<'_, B>, groups: &[Group]) -> Result<(), ModelError> {
        let (stream, dims) = (env.stream, env.dims);
        let bytes = dims.n_rows as usize * self.d as usize * 4;
        let (x, p) = (self.at(self.s.x), self.at(self.s.p));
        // The residual stream starts as the sum of the embedding, which one
        // device makes, and nothing from the others.
        // SAFETY: `x` and `p` hold the step's rows; the kept rows are in the arena and
        // the staged rows in the scratch.
        unsafe {
            stream.fill(x, 0, bytes)?;
            if self.w.embedding.is_some() {
                let source = self.embed_rows()?;
                self.layers.embed_gather(stream, env.step, dims, &source, p)?;
                self.lora_embed(stream, env.step, p, dims.n_rows)?;
                rows::splice(stream, p, self.d, &std::mem::take(&mut self.spliced))?;
                self.norm_embedding(env, p)?;
            } else {
                stream.fill(p, 0, bytes)?;
            }
        }
        self.mark(stream, Phase::Layers)?;
        self.enqueue_rope(env)?;

        let count = groups.len().max(1);
        for g in 0..count {
            let group = self.enter(env, groups, g);
            self.post(&group, g as u32)?;
        }
        // A residual of several streams: a merge sums the partial results alone, the sum goes
        // into the streams (the first is the embedding), and the half reads its input from them
        // through its stream mixer, which every device holds whole.
        let streams = self.streams.is_some();
        let block = |part: &mut Self, i: usize| -> Result<(), ModelError> {
            let block: BlockW = part.w.blocks[i].clone();
            for half in [Half::Mixer, Half::Ffn] {
                let readers = if streams { None } else { part.readers(&block, half) };
                // The post-norm of the half before this one, which is applied to the
                // summed partials before they join the residual stream.
                let post = match half {
                    Half::Mixer if i > 0 => part.w.blocks[i - 1].ffn_post_norm,
                    Half::Mixer => None,
                    Half::Ffn => block.attn_post_norm,
                }
                .map(|weight| (part.weight_at(weight), part.post_norm_eps));
                for g in 0..count {
                    let group = part.enter(env, groups, g);
                    part.collect(&group, g as u32, readers, post)?;
                    if streams {
                        // The half before this one: the feed-forward part of the block before,
                        // or this block's mixer; none before the first (the embedding).
                        let before = match half {
                            Half::Mixer => (i > 0).then_some(Half::Ffn),
                            Half::Ffn => Some(Half::Mixer),
                        };
                        part.streams_from_merged(&group, before)?;
                    }
                    if half == Half::Mixer {
                        part.dflash_tap(&group, i)?;
                    }
                    part.half(&group, i, &block, half)?;
                    part.post(&group, g as u32)?;
                }
            }
            Ok(())
        };
        // A step cut into groups crosses the link through the mesh's slots and copies, which
        // a graph of the step's stream does not hold; a step that pushes its sums is kernels.
        if groups.is_empty() && self.pushes(paths(env)?, dims.n_rows) {
            self.enqueue_blocks(env, block)?;
        } else {
            // Launch by launch, a mark behind each block (`part/progress.rs`), as
            // `enqueue_blocks` records when it launches.
            (0..self.w.blocks.len()).try_for_each(|i| {
                block(self, i)?;
                self.progress.mark(env.stream)
            })?;
        }
        let post = self
            .w
            .blocks
            .last()
            .and_then(|block| block.ffn_post_norm)
            .map(|weight| (self.weight_at(weight), self.post_norm_eps));
        for g in 0..count {
            let group = self.enter(env, groups, g);
            self.collect(&group, g as u32, None, post)?;
            if streams {
                self.streams_from_merged(&group, Some(Half::Ffn))?;
            }
        }
        Ok(())
    }

    /// Whether a sum of `n` rows is pushed by its merge kernel.
    fn pushes(&self, exchange: &Exchange<'_, B>, n: u32) -> bool {
        n <= self.push_rows
            && partial_wire_bytes(self.opts.wire(), n, self.d) <= exchange.push_bytes()
    }

    /// Sends the partial result `p` of the group's rows on its way to the
    /// other devices. The stream does not wait for it.
    fn post(&mut self, env: &StepEnv<'_, B>, slot: u32) -> Result<(), ModelError> {
        let n = env.dims.n_rows;
        let exchange = paths(env)?;
        if self.pushes(exchange, n) {
            // The merge kernel sends the rows itself.
            return Ok(());
        }
        let wire = exchange.outbox(slot)?;
        // SAFETY: `p` holds the group's rows and the outbox the wire form of
        // the most rows of a group (`Dense::links`).
        unsafe {
            self.layers.partial_to_wire(
                env.stream,
                self.opts.wire(),
                self.rows(self.s.p, self.d),
                wire,
                n,
                self.d,
            )?;
        }
        exchange.post(slot, partial_wire_bytes(self.opts.wire(), n, self.d))?;
        if self.parcels.len() <= slot as usize {
            self.parcels.resize(slot as usize + 1, DevicePtr::NULL);
        }
        self.parcels[slot as usize] = wire;
        self.mark(env.stream, Phase::Exchange)
    }

    /// Adds the sum of all devices' partial results of the group's rows to
    /// the residual stream and, for the half that `readers` belong to,
    /// normalises it: as the activations the half's products read (quantized,
    /// f16 or both), or as rows where they are prepared launch by launch.
    fn collect(
        &mut self,
        env: &StepEnv<'_, B>,
        slot: u32,
        readers: Option<Readers<'_>>,
        post: Option<(DevicePtr, f32)>,
    ) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let exchange = paths(env)?;
        let p = self.rows(self.s.p, self.d);
        // The sum goes into the residual stream, or for a residual of several streams into
        // `merged`, from zero.
        let x = match self.streams.is_some() {
            false => self.rows(self.s.x, self.d),
            true => {
                let merged = self.rows(self.s.merged, self.d);
                // SAFETY: `merged` holds the step's rows of `d` values.
                unsafe { stream.fill(merged, 0, (u64::from(n) * u64::from(self.d) * 4) as usize)? };
                merged
            }
        };
        let (norm, normed, norm_weight, plain_rows) = match (readers, post) {
            (None, None) => (MergeNorm::None, Normed::No, DevicePtr::NULL, false),
            (None, Some((post_weight, post_eps))) => {
                (MergeNorm::PostNone { post_weight, post_eps }, Normed::No, DevicePtr::NULL, false)
            }
            (Some(readers), post) => {
                let weight = readers.weight;
                let forms = self.forms(readers.mats(), n)?;
                let (act_q, act_h) = (self.at(self.s.act_q), self.at(self.s.act_h));
                let prepared = Prepared { int8: forms.int8, f16: forms.f16 };
                // What reads the plain f32 normalised rows: a LoRA delta on a product of this half,
                // when one of its adapters is active on this step, and the norm the indexer's
                // queries are made of. Modes other than `Rows` write other activation forms; the
                // fallback below writes the rows into `xn` for them.
                let plain_rows = readers.plain
                    || readers
                        .mats()
                        .iter()
                        .any(|m| m.lora != NO_LORA && self.lora_group_active(m.lora));
                match (forms.batched, forms.int8, forms.f16, post) {
                    // The decode kernels in several launches quantize the rows
                    // launch by launch (`Part::prepare`), from the rows.
                    (true, .., None) => {
                        let out = self.rows(self.s.xn, self.d);
                        (MergeNorm::Rows { weight, out }, Normed::Rows, weight, plain_rows)
                    }
                    (true, .., Some((post_weight, post_eps))) => {
                        let out = self.rows(self.s.xn, self.d);
                        (
                            MergeNorm::PostRows { post_weight, post_eps, weight, out },
                            Normed::Rows,
                            weight,
                            plain_rows,
                        )
                    }
                    (false, false, false, None) => {
                        let out = self.rows(self.s.xn, self.d);
                        (MergeNorm::Rows { weight, out }, Normed::Rows, weight, plain_rows)
                    }
                    (false, false, false, Some((post_weight, post_eps))) => {
                        let out = self.rows(self.s.xn, self.d);
                        (
                            MergeNorm::PostRows { post_weight, post_eps, weight, out },
                            Normed::Rows,
                            weight,
                            plain_rows,
                        )
                    }
                    (false, true, false, None) => (
                        MergeNorm::Quantized { weight, act: act_q },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                    (false, true, false, Some((post_weight, post_eps))) => (
                        MergeNorm::PostQuantized { post_weight, post_eps, weight, act: act_q },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                    (false, false, true, None) => (
                        MergeNorm::F16 { weight, act: act_h },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                    (false, false, true, Some((post_weight, post_eps))) => (
                        MergeNorm::PostF16 { post_weight, post_eps, weight, act: act_h },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                    (false, true, true, None) => (
                        MergeNorm::Both { weight, quantized: act_q, f16: act_h },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                    (false, true, true, Some((post_weight, post_eps))) => (
                        MergeNorm::PostBoth {
                            post_weight,
                            post_eps,
                            weight,
                            quantized: act_q,
                            f16: act_h,
                        },
                        Normed::Prepared(prepared),
                        weight,
                        plain_rows,
                    ),
                }
            }
        };
        if self.pushes(exchange, n) {
            let push = exchange.push()?;
            // SAFETY: `p` and `x` hold the group's rows; the norm's buffers
            // are the scratch of the step, sized for its most rows; the other
            // device enqueues the same merge (the parts run the same step).
            unsafe {
                self.layers.merge_push(
                    stream,
                    self.opts.wire(),
                    p,
                    x,
                    push,
                    n,
                    self.d,
                    norm,
                    self.eps,
                )?;
            }
        } else {
            let own = self
                .parcels
                .get(slot as usize)
                .copied()
                .filter(|p| *p != DevicePtr::NULL)
                .ok_or_else(|| invalid("a merge without a posted partial result"))?;
            let peers = exchange.arrive(slot)?;
            self.mark(stream, Phase::Wait)?;
            // SAFETY: `x` holds the group's rows; the parcels are the slot's
            // regions of the mesh, which hold the wire form of the group
            // (posted by every device with the same row count); the norm's
            // buffers as above.
            unsafe {
                self.layers.merge_wire(
                    stream,
                    self.opts.wire(),
                    x,
                    own,
                    peers,
                    exchange.links.slot_bytes(),
                    self.n_devices as u32 - 1,
                    self.index as u32,
                    n,
                    self.d,
                    norm,
                    self.eps,
                )?;
            }
            exchange.consumed(slot)?;
        }
        if plain_rows && !matches!(norm, MergeNorm::Rows { .. } | MergeNorm::PostRows { .. }) {
            // The merge wrote a prepared form only; a LoRA delta on a product of this half or the
            // indexer's norm reads the f32 normalised rows, which the standalone path also leaves in `xn`.
            let xn = self.rows(self.s.xn, self.d);
            // SAFETY: `x` holds the group's rows and `weight` is this device's norm weight.
            unsafe {
                self.kernels.rms_norm_f32(stream, x, norm_weight, xn, self.d, n, self.eps)?;
            }
        }
        self.normed = normed;
        self.mark(stream, Phase::Exchange)?;
        self.mark_merge();
        Ok(())
    }
}
