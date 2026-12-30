//! The indexer of sparse attention (Qwen Sparse Attention, the `qwen4exp` architecture's): the
//! pooled keys of an attention layer's blocks, the block scores of the rows past the dense
//! limit, the selection of the cells each row reads and its hand-over to the attention plan,
//! with `ares_cuda::Q4Kernels`'s methods (read `ares_cuda::q4` for what they compute). Both
//! backends have them: `ares-vulkan`'s `Q4Kernels` has the same entry points with the same
//! arguments.
//!
//! The shapes and records of the calls are `ares-cuda`'s plain data, as everywhere in this
//! crate; the Vulkan side converts them into its twins.

use crate::{
    CommitSet, DevicePtr, Gpu, IndexNorm, IndexerShape, KeyFormat, Result, SelectionRule, StepDims,
};

/// The indexer's kernels on a device, with `ares_cuda::Q4Kernels`'s methods of these names.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait IndexerKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    unsafe fn indexer_window(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: IndexerShape,
        format: KeyFormat,
        norm: IndexNorm,
        attn_rows: DevicePtr,
        iq: Option<DevicePtr>,
        raw: DevicePtr,
        q_norm: DevicePtr,
        k_norm: DevicePtr,
        rope: DevicePtr,
        u_out: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
        key_table: DevicePtr,
        key_pool: DevicePtr,
    ) -> Result<()>;
    unsafe fn indexer_commit(
        &self,
        stream: &B::Stream,
        step: DevicePtr,
        dims: StepDims,
        shape: IndexerShape,
        which: CommitSet,
        attn_rows: DevicePtr,
        raw: DevicePtr,
        rope: DevicePtr,
        carry: DevicePtr,
        carry_stride: u64,
    ) -> Result<()>;
    unsafe fn block_scores(
        &self,
        stream: &B::Stream,
        shape: IndexerShape,
        format: KeyFormat,
        attn_rows: DevicePtr,
        u: DevicePtr,
        weights: Option<DevicePtr>,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        scores: DevicePtr,
        row0: u32,
        n_rows: u32,
        max_blocks: u32,
    ) -> Result<()>;
    /// `ares_cuda::Q4Kernels::block_scores_of_many`: the scores of the rows of a step of many. A
    /// backend without kernels for them takes its others.
    unsafe fn block_scores_of_many(
        &self,
        stream: &B::Stream,
        shape: IndexerShape,
        format: KeyFormat,
        attn_rows: DevicePtr,
        u: DevicePtr,
        weights: Option<DevicePtr>,
        key_table: DevicePtr,
        key_pool: DevicePtr,
        scores: DevicePtr,
        row0: u32,
        n_rows: u32,
        max_blocks: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantees.
        unsafe {
            self.block_scores(
                stream, shape, format, attn_rows, u, weights, key_table, key_pool, scores, row0,
                n_rows, max_blocks,
            )
        }
    }
    unsafe fn select(
        &self,
        stream: &B::Stream,
        shape: IndexerShape,
        rule: SelectionRule,
        attn_rows: DevicePtr,
        scores: DevicePtr,
        tables: Option<DevicePtr>,
        lists: DevicePtr,
        counts: DevicePtr,
        row0: u32,
        n_rows: u32,
        score_stride: u32,
        cap: u32,
    ) -> Result<()>;
    unsafe fn hand_over(
        &self,
        stream: &B::Stream,
        hands: DevicePtr,
        counts: DevicePtr,
        ranges: DevicePtr,
        items: DevicePtr,
        n_rows: u32,
    ) -> Result<()>;
}
