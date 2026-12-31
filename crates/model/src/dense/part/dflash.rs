//! The DFlash drafter in a part of `qwen35`: what the 27B gives the shared
//! drafter (`crate::dflash`).
//!
//! - **Its taps** are the residual stream `x` before each target block, one
//!   stream of rows of `d` values. Under a tensor split every device holds it
//!   bit for bit after the merge, so the drafter's device reads its own copy.
//! - **Its embedding of a token** is the row of the table in page-locked host
//!   memory, decoded on the host: the newest token of each sequence that
//!   drafts, and the mask token once at open.
//! - **Its draft head** is the draft plan's: the first rows of the output head
//!   on the drafter's device (the draft vocabulary when there is one), in
//!   whatever layout they have, multiplied by the part's own products. The selector
//!   gets these logits without the model's logit scale and soft cap.
//!
//! The drafter is on the device of the draft plan. Under a layer split that is the last one,
//! which gets the taps of the layers before its own with the rows (`part/handover.rs`).

use ares_core::Ledger;
use ares_gpu::{DeviceBuffer as _, DevicePtr, Gpu};
use ares_runtime::ModelError;

use super::{Part, Prepared, StepEnv, invalid};
use crate::dense::DenseArchitecture;
use crate::dense::Options;
use crate::dense::Shape;
use crate::dense::Tensors;
use crate::dense::placement::Placement;
use crate::dflash::{Drafter, DrafterSetup, PassSeq};
use crate::pipeline::dflash::TapAt;

/// Opens the drafter of `opts` on device `index` when that is the device of
/// the draft plan; `None` on any other device or without a drafter.
#[allow(clippy::too_many_arguments)]
pub(super) fn open<B: Gpu>(
    c: &Shape,
    weights: &Tensors<'_>,
    placement: &Placement,
    opts: &Options,
    index: usize,
    device: &B::Device,
    kernels: &B::Kernels,
    ledger: &mut Ledger,
    max_slots: u32,
) -> Result<Option<Drafter<B>>, ModelError> {
    let Some(file) = &opts.dflash else { return Ok(None) };
    let Some(plan) = placement.draft.as_ref().filter(|d| d.device == index) else {
        return Ok(None);
    };
    file.config.tap_for(c.n_ctx, false).map_err(|e| invalid(e.to_string()))?;
    let mask_row = embedding_row(weights, file.config.mask_token)?;
    let setup = DrafterSetup {
        max_slots,
        max_rows: opts.max_rows,
        window_rows: opts.window_rows,
        head_rows: plan.head_rows,
        trees: opts.trees,
    };
    let (n_embd, n_layer, n_vocab) = (c.n_embd, c.n_layer(), c.n_vocab);
    Ok(Some(file.open_drafter(n_embd, n_layer, n_vocab, device, kernels, ledger, setup, mask_row)?))
}

/// The row of `token` of the model's embedding table as f32, from the file.
fn embedding_row(weights: &Tensors<'_>, token: u32) -> Result<Vec<f32>, ModelError> {
    let m = &weights.embedding;
    if token as usize >= m.rows() {
        return Err(invalid(format!("token {token} past the embedding table")));
    }
    let mut out = vec![0f32; m.cols()];
    m.decode_row(token as usize, &mut out);
    Ok(out)
}

impl<B: Gpu, A: DenseArchitecture> Part<B, A> {
    /// Whether this part holds a DFlash drafter.
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// The drafter of this part, for its report and its tests.
    pub fn dflash(&self) -> Option<&Drafter<B>> {
        self.dflash.get()
    }

    /// Tells the drafter that the step enqueued next has no pass.
    pub fn dflash_no_pass(&mut self) {
        self.dflash.no_pass();
    }

    /// The start of a step: the drafter is told its rows, whose taps the
    /// blocks give it and which it injects at the end.
    pub(super) fn dflash_begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.dflash.begin(env.stream, env.segments, env.trees)
    }

    /// Puts the accepted paths of a draft tree from the last step into the
    /// drafter's ring at their canonical cells.
    pub fn dflash_tree_commit(
        &mut self,
        kernels: &B::Kernels,
        stream: &B::Stream,
        commits: &[crate::dflash::TreeInject],
    ) -> Result<(), ModelError> {
        self.dflash.inject_tree(kernels, stream, commits)
    }

    /// Before block `i` of this part: the residual stream of the step's rows (of the
    /// group being enqueued) when the block is a target layer, for the drafter here or
    /// on its way to the drafter's device.
    pub(super) fn dflash_tap(&mut self, env: &StepEnv<'_, B>, i: usize) -> Result<(), ModelError> {
        let layer = self.w.blocks[i].layer;
        if !self.dflash.is_some() {
            return self.hand_tap(env, layer);
        }
        let x =
            self.scratch.ptr().offset(self.s.x + u64::from(self.row_base) * u64::from(self.d) * 4);
        let at = TapAt {
            src: x,
            streams: 1,
            stream_pitch: 0,
            row_pitch: self.d,
            first: self.row_base,
            rows: env.dims.n_rows,
        };
        self.dflash.tap(&self.kernels, env.stream, layer, || at)
    }

    /// After the model's blocks: the step's rows into the drafter's ring.
    pub(super) fn dflash_inject(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        self.dflash.inject(&self.kernels, env.stream)
    }

    /// The drafter's pass for the windows `seqs` of a step that only drafts:
    /// the layers, the draft head and the selector. The drafts go into the
    /// step record's token array and into `list` at each window's place.
    pub fn dflash_pass(
        &mut self,
        stream: &B::Stream,
        record_tokens: DevicePtr,
        seqs: &[PassSeq],
        list: DevicePtr,
    ) -> Result<(), ModelError> {
        if !self.dflash.is_some() {
            return Err(invalid("no DFlash drafter"));
        }
        // The draft head is the part's own products, which need the part while the drafter
        // runs: the hooks are out of it for the pass. Its rows are the drafter's own records,
        // not the step's rows whose scales `lora_step` names: it drafts without adapter deltas.
        let mut hooks = std::mem::take(&mut self.dflash);
        let lora = self.lora_step.take();
        self.lora_step.set(None);
        let active = std::mem::take(&mut self.lora_active);
        let result = (|| {
            let table = self.dflash_table.as_ref().ok_or_else(|| {
                invalid("the DFlash drafter needs the embedding table in host memory")
            })?;
            let shape = table.shape();
            let decode = |token: u32| -> Vec<f32> {
                let mut out = vec![0f32; shape.n_embd as usize];
                if let Some(row) = table.row(token) {
                    // A row of whole blocks decodes; a token past the table is
                    // zeros, as the gather gives it.
                    let _ = ares_quant::dequantize(shape.ty, row, &mut out);
                }
                out
            };
            let (h, rows) = hooks.pass_layers(&self.kernels, stream, seqs, &decode)?;
            let head = self.w.draft_head.ok_or_else(|| invalid("no draft head on this device"))?;
            // SAFETY: `h` holds `rows` rows of `d` values and the drafter's
            // logits `rows` rows of the draft head; the part's activation
            // scratch holds a step of `max_rows` rows, more than `rows`.
            unsafe {
                self.prepare(stream, h, self.d, rows, &[&head], Prepared::default())?;
                self.product(stream, &head, h, rows, hooks.logits())?;
            }
            // The head's logits as they are, without the model's logit scale and soft cap: whether
            // the selector's logits have either is for the drafter's file to say, and a file that
            // names one is refused (`dflash/config.rs`).
            hooks.pass_select(&self.kernels, stream, self.head_tokens(), record_tokens, Some(list))
        })();
        self.lora_step.set(lora);
        self.lora_active = active;
        self.dflash = hooks;
        result
    }
}
