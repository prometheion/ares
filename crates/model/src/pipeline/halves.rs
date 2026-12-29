//! The halves of a layer that more than one architecture computes the same, in either pipeline
//! (step 10 and Q7 of `docs/dev/architecture/pipelines.md`): the recurrent block (the gated
//! delta rule with its gated norm, gated as the shape says) and attention, its output gated or
//! not, with the indexer of sparse attention where the layer has one. A part calls them between
//! its read and write of the half; what it does
//! for each operation is its pipeline's ([`Ops`]: the dense part's in `dense/halves.rs`, the
//! mixture's in `mixture/part/halves.rs`), so that one layer graph runs in both.
//!
//! - A recurrent layer: the projections of the input to the queries, keys and values (one
//!   matrix, or three), the output gate `z`, beta and the decay's input; the convolution and the gated
//!   delta rule over the block's state; the gated norm with `z`; the output projection.
//! - An attention layer: the query with its output gate per head (and the indexer's query),
//!   the keys and the values (and the indexer's keys); the norms of the query and key heads
//!   (where the layer has them) and the rotation; the append to the K/V pool (and the indexer's
//!   window and commit of its pooled keys, with the queries of an indexer that norms their input
//!   made behind the other products);
//!   where the layer has an indexer, its selection of the cells a row reads; the
//!   attention gated by the sigmoid of the gate, where the layer has one, which is in the
//!   queries' matrix or in one of its own ([`GateW`]); the output projection.
//!
//! The products of one input into separate outputs run side by side where the backend can
//! ([`Ops::independent`]). The feed-forward half is the pipeline's: SwiGLU in the dense
//! pipeline (`dense/halves.rs`), the experts in the mixture's.

use ares_gpu::{AttentionShape, DevicePtr};
use ares_runtime::ModelError;

use crate::blocks::recurrent::Inputs;
use crate::pipeline::shape::QueryNorm;
use crate::pipeline::weights::{AttentionW, GateW, IndexerW, Mat, ProjectionW, RecurrentW};

/// A scratch buffer of the step's rows a half writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Buffer {
    /// The recurrent block's output gate.
    Z,
    /// The queries after their norm and rotation (attention), the recurrent block's queries.
    Query,
    /// The output before its projection; before the attention writes it, the input of the
    /// indexer's queries where that is normed ([`QueryNorm::Input`]).
    Out,
    /// The attention's queries with their gates, as the product writes them.
    QueryGate,
    /// The keys as the product writes them.
    KeyRaw,
    Value,
    /// The keys after their norm and rotation.
    Key,
    /// The attention's output gate.
    Gate,
    /// The indexer's queries.
    IndexQuery,
    /// The weights of the indexer's query heads.
    IndexWeight,
}

/// What a product reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    /// The half's input, as its read prepared it.
    Half,
    /// The output of the recurrent block or the attention, as the last preparation left it.
    Core,
}

/// The marks of a half for the profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// Behind products of weights.
    Products,
    /// Behind the recurrent block's window and gated norm.
    Recurrent,
    /// Behind the attention.
    Attention,
}

/// What a part of a pipeline does for each operation of the halves, on one device, for the
/// step's rows.
///
/// # Safety
///
/// The unsafe operations enqueue kernels on the step's stream: the caller (a half of this
/// module) hands them buffers of [`Ops::buffer`] sized for the step's rows and weights of the
/// part's arena; the part's own buffers (the state, the pools, the tables, the plan) are its
/// guarantee.
pub(crate) trait Ops {
    /// The step being enqueued.
    type Env<'e>;
    /// Where a recurrent layer's state lies.
    type RecurrentAt;
    /// Where an attention layer's K and V (and the indexer's keys) lie.
    type AttentionAt;

    /// The rows of the step in buffer `b`, `width` values a row.
    fn buffer(&self, b: Buffer, width: u32) -> Result<DevicePtr, ModelError>;
    /// Where a half writes its output: the part's partial rows.
    fn partial(&self) -> DevicePtr;
    /// The next launches do not depend on the last one (`ares_gpu::Stream::next_independent`).
    fn independent(&self, env: &Self::Env<'_>);
    fn mark(&mut self, env: &Self::Env<'_>, mark: Mark) -> Result<(), ModelError>;

    /// Prepares the half's input in the forms its products read where its read did not.
    unsafe fn prepare_input(&self, env: &Self::Env<'_>) -> Result<(), ModelError>;
    /// `y = m x` for the step's rows.
    unsafe fn product(
        &self,
        env: &Self::Env<'_>,
        m: &Mat,
        x: Input,
        y: DevicePtr,
    ) -> Result<(), ModelError>;
    /// `ya = a x` and `yb = b x` for the step's rows: two products of one input, which a part
    /// may run in one launch (the mixture's decode steps, #265). By default the two products,
    /// independent of each other.
    unsafe fn product_two(
        &self,
        env: &Self::Env<'_>,
        a: &Mat,
        ya: DevicePtr,
        b: &Mat,
        yb: DevicePtr,
        x: Input,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe {
            self.product(env, a, x, ya)?;
            self.independent(env);
            self.product(env, b, x, yb)
        }
    }
    /// Prepares `x` (`n_in` values a row) as the products of `mats` read it ([`Input::Core`]).
    unsafe fn prepare_for(
        &self,
        env: &Self::Env<'_>,
        x: DevicePtr,
        n_in: u32,
        mats: &[&Mat],
    ) -> Result<(), ModelError>;

    /// Where the recurrent block's inputs go: the shared scratch, or the kept buffers of a
    /// step that verifies drafts.
    fn recurrent_inputs(
        &self,
        env: &Self::Env<'_>,
        at: &Self::RecurrentAt,
        r: &RecurrentW,
    ) -> Result<Inputs, ModelError>;
    /// The convolution and the gated delta rule of the step's rows over the block's state.
    #[allow(clippy::too_many_arguments)]
    unsafe fn recurrent_window(
        &self,
        env: &Self::Env<'_>,
        at: &Self::RecurrentAt,
        io: &Inputs,
        q: DevicePtr,
        out: DevicePtr,
        r: &RecurrentW,
    ) -> Result<(), ModelError>;
    /// The gated norm of the block's output `o` with `z`, prepared for the output projection.
    unsafe fn gated_norm(
        &self,
        env: &Self::Env<'_>,
        r: &RecurrentW,
        o: DevicePtr,
        z: DevicePtr,
    ) -> Result<(), ModelError>;

    /// The size of a head of the attention layer.
    fn head_dim(&self, at: &Self::AttentionAt) -> u32;
    /// Where the indexer's keys go before their window: the shared scratch, or the kept buffer
    /// of a step that verifies drafts.
    fn index_keys(
        &self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
    ) -> Result<DevicePtr, ModelError>;
    /// The norms of the query and key heads, where the layer has them, and the rotation; with
    /// `gate`, the output gate apart from the queries.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_prep(
        &self,
        env: &Self::Env<'_>,
        shape: AttentionShape,
        qg: DevicePtr,
        k_raw: DevicePtr,
        a: &AttentionW,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        k: DevicePtr,
    ) -> Result<(), ModelError>;
    /// The step's keys and values into the K/V pool.
    unsafe fn append(
        &self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
        n_kv: u32,
        k: DevicePtr,
        v: DevicePtr,
    ) -> Result<(), ModelError>;
    /// The norm of the half's input that the indexer's queries are made of, into `to`
    /// ([`QueryNorm::Input`]).
    unsafe fn index_input(
        &self,
        env: &Self::Env<'_>,
        ix: &IndexerW,
        to: DevicePtr,
    ) -> Result<(), ModelError>;
    /// The indexer's window over its keys `raw` with its queries `iq` (normed in place where the
    /// window norms them, [`QueryNorm::Heads`]), and the commit of its pooled keys.
    unsafe fn index(
        &self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
        ix: &IndexerW,
        iq: DevicePtr,
        raw: DevicePtr,
    ) -> Result<(), ModelError>;
    /// Where the layer's K and V beyond VRAM are staged for the attention, if they are.
    fn far_stage(
        &mut self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
    ) -> Result<Option<DevicePtr>, ModelError>;
    /// The indexer's selection of the cells each row past its dense limit reads, where the
    /// step has such rows, by its queries and the weights of their heads where it has some.
    unsafe fn select(
        &self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
        iq: DevicePtr,
        weights: Option<DevicePtr>,
    ) -> Result<(), ModelError>;
    /// The attention of the step's rows over the cells the plan gives them.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attend(
        &self,
        env: &Self::Env<'_>,
        at: &Self::AttentionAt,
        n_kv: u32,
        q: DevicePtr,
        gate: Option<DevicePtr>,
        o: DevicePtr,
        stage: Option<DevicePtr>,
    ) -> Result<(), ModelError>;
}

/// The recurrent half of a layer into the part's partial rows.
pub(crate) fn recurrent<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    r: &RecurrentW,
    at: &P::RecurrentAt,
) -> Result<(), ModelError> {
    let shape = r.shape;
    let io = part.recurrent_inputs(env, at, r)?;
    let (z, o) =
        (part.buffer(Buffer::Z, shape.value_dim())?, part.buffer(Buffer::Out, shape.value_dim())?);
    let q = part.buffer(Buffer::Query, shape.key_dim())?;
    // SAFETY: the buffers are the part's scratch for the step's rows, the weights its arena's
    // (the trait's contract); the kept buffers of a step that verifies drafts hold its rows.
    unsafe {
        part.prepare_input(env)?;
        match &r.qkv {
            ProjectionW::One(qkv) => part.product_two(env, qkv, io.qkv, &r.z, z, Input::Half)?,
            ProjectionW::Apart([mq, mk, mv]) => {
                let [to_q, to_k, to_v] = io.parts(shape);
                part.product_two(env, mq, to_q, mk, to_k, Input::Half)?;
                part.independent(env);
                part.product_two(env, mv, to_v, &r.z, z, Input::Half)?;
            }
        }
        part.independent(env);
        part.product_two(env, &r.beta, io.beta, &r.alpha, io.alpha, Input::Half)?;
        part.mark(env, Mark::Products)?;
        part.recurrent_window(env, at, &io, q, o, r)?;
        part.gated_norm(env, r, o, z)?;
        part.mark(env, Mark::Recurrent)?;
        part.product(env, &r.out, Input::Core, part.partial())?;
    }
    part.mark(env, Mark::Products)
}

/// The attention half of a layer into the part's partial rows. With `keys_only` the rows write
/// their keys and values and the indexer's keys and read nothing: what a draft block does to
/// follow the model (the mixture's `part/mtp.rs`).
pub(crate) fn attend<P: Ops>(
    part: &mut P,
    env: &P::Env<'_>,
    a: &AttentionW,
    at: &P::AttentionAt,
    keys_only: bool,
) -> Result<(), ModelError> {
    let hd = part.head_dim(at);
    let (hq, hkv) = (a.n_head * hd, a.n_kv * hd);
    let in_query = matches!(a.gate, GateW::InQuery);
    let qg = part.buffer(Buffer::QueryGate, if in_query { 2 * hq } else { hq })?;
    let (k_raw, v) = (part.buffer(Buffer::KeyRaw, hkv)?, part.buffer(Buffer::Value, hkv)?);
    let (q, gate) = (part.buffer(Buffer::Query, hq)?, part.buffer(Buffer::Gate, hq)?);
    let (k, o) = (part.buffer(Buffer::Key, hkv)?, part.buffer(Buffer::Out, hq)?);
    let index = match &a.indexer {
        Some(ix) => {
            Some((ix, part.buffer(Buffer::IndexQuery, ix.q.n_out)?, part.index_keys(env, at)?))
        }
        None => None,
    };
    let weights = match a.indexer.as_ref().and_then(|ix| ix.weights.as_ref()) {
        Some(m) => Some((m, part.buffer(Buffer::IndexWeight, m.n_out)?)),
        None => None,
    };
    // Rows that only write keys prepare the keys alone: their buffers of queries may hold
    // fewer rows (the mixture's `Options::whole_rows`).
    let n_head = if keys_only { 0 } else { a.n_head };
    let shape = AttentionShape {
        n_head,
        n_kv_head: a.n_kv,
        head_dim: hd,
        separate_gate: !in_query,
        normal_rope: a.normal_rope,
    };
    // SAFETY: scratch and weights as in `recurrent`; the tables hold the entries the plan names
    // (the plan was built from their host copy) and the pools the pages those entries name.
    unsafe {
        part.prepare_input(env)?;
        // Rows that only write keys read nothing: their queries are whatever the buffers hold,
        // and nothing below looks at what comes of them.
        if !keys_only {
            part.product(env, &a.q, Input::Half, qg)?;
            if let GateW::Own(g) = &a.gate {
                part.independent(env);
                part.product(env, g, Input::Half, gate)?;
            }
            part.independent(env);
        }
        part.product_two(env, &a.k, k_raw, &a.v, v, Input::Half)?;
        if let Some((ix, iq, raw)) = index {
            part.independent(env);
            if keys_only || ix.query_norm == QueryNorm::Input {
                part.product(env, &ix.k, Input::Half, raw)?;
            } else {
                part.product_two(env, &ix.q, iq, &ix.k, raw, Input::Half)?;
            }
            if !keys_only {
                if let Some((m, to)) = weights {
                    part.independent(env);
                    part.product(env, m, Input::Half, to)?;
                }
                // Behind every product of the half's input, whose prepared rows may lie where
                // those of the normed one go.
                if ix.query_norm == QueryNorm::Input {
                    let normed = part.buffer(Buffer::Out, ix.q.n_in)?;
                    part.index_input(env, ix, normed)?;
                    part.prepare_for(env, normed, ix.q.n_in, &[&ix.q])?;
                    part.product(env, &ix.q, Input::Core, iq)?;
                }
            }
        }
        part.mark(env, Mark::Products)?;
        part.attention_prep(env, shape, qg, k_raw, a, q, in_query.then_some(gate), k)?;
        // The rows of a replay read cells that are cached already and append none to the
        // shared pages; ring layers still write them, rebuilding their rings.
        part.append(env, at, a.n_kv, k, v)?;
        if let Some((ix, iq, raw)) = index {
            part.index(env, at, ix, iq, raw)?;
        }
        if keys_only {
            return part.mark(env, Mark::Attention);
        }
        let stage = part.far_stage(env, at)?;
        if let Some((_, iq, _)) = index {
            part.select(env, at, iq, weights.map(|(_, at)| at))?;
        }
        let gate = (!matches!(a.gate, GateW::None)).then_some(gate);
        part.attend(env, at, a.n_kv, q, gate, o, stage)?;
        part.mark(env, Mark::Attention)?;
        part.prepare_for(env, o, a.out.n_in, &[&a.out])?;
        part.product(env, &a.out, Input::Core, part.partial())?;
    }
    part.mark(env, Mark::Products)
}
