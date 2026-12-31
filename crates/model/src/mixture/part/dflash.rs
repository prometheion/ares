//! The DFlash drafter in a part of a mixture: what a mixture gives the
//! shared drafter (`crate::dflash`).
//!
//! - **Its taps** follow the drafter's tap (`dflash.target_feature_tap`, or
//!   the target's default): the mean of the four hyper-connection streams
//!   before each target layer (the residual after the read of the layer's
//!   first stream mixer, `hc` streams of `n` values), or what the layer's
//!   first half reads, the mixed streams the read leaves as activations at
//!   `m` (one row of `n` values, before the half runs). Qwen4-35B-A3B's
//!   drafter reads the latter.
//! - **Its embedding of a token** is the row decoded on the host from the
//!   mapped file, as the model's own rows are.
//! - **Its draft head** is the output head after the final norm, in the file's
//!   layout, multiplied by the drafter's own products.
//!
//! The drafter is on the part that holds the streams of every layer and the
//! head: one device alone, or the mixer of two devices on every layer. A split
//! by layers would have to send the taps of the first device's layers to the
//! second; it is not built.
//!
//! **On a device of its own** (`--draft-device`, `pipeline::away`) the part
//! still gives the taps and drives the drafter: the tap's rows are taken
//! here, the rows go to the drafter's device, and its drafts come back.

use ares_core::Ledger;
use ares_gpu::DevicePtr;
use ares_runtime::ModelError;

use super::{Part, Role, StepEnv, invalid};
use crate::dflash::{Drafter, DrafterSetup, File, PassSeq, Tap};
use crate::mixture::backend::prelude::*;
use crate::pipeline::away::{Away, DraftHead};
use crate::pipeline::dflash::{Hooks, TapAt};

impl<B: MixtureGpu> Part<B> {
    /// Opens the drafter of `file` on this part, which must hold the streams
    /// of every layer the drafter reads and the head. `mask_row` is the
    /// model's embedding of the mask token. With `away` the drafter is on that
    /// device with that copy of the draft head, and this part drives it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_dflash(
        &mut self,
        file: &File,
        device: &B::Device,
        ledger: &mut Ledger,
        max_slots: u32,
        n_layer: usize,
        n_vocab: usize,
        head_rows: u32,
        mask_row: Vec<f32>,
        tap: Tap,
        away: Option<(Away<B>, DraftHead<B>)>,
    ) -> Result<(), ModelError> {
        if self.role == Role::Worker || self.w.head.is_none() {
            return Err(invalid(
                "the DFlash drafter needs the device that holds the streams and the head",
            ));
        }
        self.dflash_tap = tap;
        let held: Vec<usize> = self.w.layers.iter().map(|l| l.layer).collect();
        if let Some(layer) =
            file.config.target_layers.iter().find(|l| !held.contains(&(**l as usize)))
        {
            return Err(invalid(format!(
                "the DFlash drafter reads layer {layer}, which another device holds: the drafter \
                 is not built for a split by layers"
            )));
        }
        let setup = DrafterSetup {
            max_slots,
            max_rows: self.opts.max_rows,
            window_rows: self.opts.window_rows,
            head_rows,
            trees: self.opts.trees,
        };
        let n = self.n as usize;
        self.dflash = match away {
            None => Hooks::new(Some(file.open_drafter(
                n,
                n_layer,
                n_vocab,
                device,
                &self.kernels,
                ledger,
                setup,
                mask_row,
            )?)),
            Some((mut away, head)) => {
                let (on, books) = (away.device.clone(), &mut away.ledger);
                let drafter = file.open_drafter(
                    n,
                    n_layer,
                    n_vocab,
                    &on,
                    &away.kernels,
                    books,
                    setup,
                    mask_row,
                )?;
                // A step of up to `MAX_BATCH` rows may run as recorded graphs
                // (`Part::records_layers`): its taps wait for the end of the step.
                Hooks::away(drafter, away, head, device, ledger, ares_gpu::MAX_BATCH)?
            }
        };
        Ok(())
    }

    /// The drafter's own device, when it is on one.
    pub(crate) fn dflash_away(&self) -> Option<&Away<B>> {
        self.dflash.away_device()
    }

    /// Where the drafts of the last pass of a drafter on a device of its own are
    /// on this part's device.
    pub(crate) fn dflash_away_list(&self) -> Option<DevicePtr> {
        self.dflash.away_list()
    }

    /// The drafter of this part, for its report and its tests.
    pub fn dflash(&self) -> Option<&Drafter<B>> {
        self.dflash.get()
    }

    pub(crate) fn dflash_mut(&mut self) -> Option<&mut Drafter<B>> {
        self.dflash.get_mut()
    }

    /// Tells the drafter that the step enqueued next has no pass.
    pub fn dflash_no_pass(&mut self) {
        self.dflash.no_pass();
    }

    /// The start of a step: the drafter is told its rows.
    pub fn dflash_begin(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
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

    /// After the read of the first mixer of model layer `layer`: its tap, when
    /// the drafter reads it.
    pub(super) fn dflash_tap(
        &mut self,
        env: &StepEnv<'_, B>,
        layer: usize,
    ) -> Result<(), ModelError> {
        let rows = env.record.dims().n_rows;
        let (src, streams, stream_pitch, row_pitch) = match self.dflash_tap {
            Tap::LayerInput => (self.r(), self.hc, u64::from(self.n), self.wide),
            Tap::AttentionInput => (self.act_values(self.f.s.m, self.n, rows), 1, 0, self.n),
        };
        let at = TapAt { src, streams, stream_pitch, row_pitch, first: 0, rows };
        self.dflash.tap(&self.kernels, env.stream, layer, || at)
    }

    /// After the model's layers: the step's rows into the drafter's ring.
    pub fn dflash_inject(&mut self, stream: &B::Stream) -> Result<(), ModelError> {
        self.dflash.inject(&self.kernels, stream)
    }

    /// The drafter's pass for the windows `seqs` of a step that only drafts:
    /// the layers, the draft head (the head view's first rows of the output
    /// head) and the selector. `embed` decodes a row of the embedding table.
    /// The drafts go into the step record's token array and into `list` (the
    /// MTP block's when it drafts on this device too), or the drafter's own.
    pub fn dflash_pass(
        &mut self,
        stream: &B::Stream,
        record_tokens: DevicePtr,
        seqs: &[PassSeq],
        embed: &dyn Fn(u32) -> Vec<f32>,
        list: Option<DevicePtr>,
    ) -> Result<(), ModelError> {
        if self.dflash.is_away() {
            return self.dflash.pass_away(stream, seqs, embed);
        }
        let head = self.w.head.ok_or_else(|| invalid("no head on this part"))?;
        let output = self.w.mat(&head.output);
        let tokens = self.head_tokens();
        let (h, rows) = self.dflash.pass_layers(&self.kernels, stream, seqs, embed)?;
        let (ty, range) = (head.output.ty, head.output.range);
        if let Some(d) = self.dflash.get() {
            d.head_product(&self.kernels, stream, ty, range, output, h, rows)?;
        }
        self.dflash.pass_select(&self.kernels, stream, tokens, record_tokens, list)
    }
}
