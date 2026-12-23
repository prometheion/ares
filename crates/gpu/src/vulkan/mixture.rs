//! The mixture pipeline's kernels on Vulkan: the experts, the stream mixer and the exchange of
//! two devices, forwarded to `ares-vulkan`'s twins with the plain data converted. What
//! `ares-vulkan` does not have is refused by name: the experts read in RAM and their price
//! (#214), the many-row expert kernels ([`NoExpertRows`]) and the exchange of two devices on
//! every layer (and a fused read's part of it), which needs a route into the peer's memory that
//! a kernel writes and polls.

use ares_core::GgmlType;
use ares_vulkan::Stream;

use super::{Vulkan, vk};
use crate::{
    Arrival, Departure, Departures, DevicePtr, ExpertChoice, ExpertSample, ExpertShape, InRamPrice,
    MixerMatrix, Prune, PruneLayer, PruneRule, PruneWeights, ReadWrite, Result,
};

/// What a Vulkan device refuses, by name.
fn unsupported(device: &ares_vulkan::Device, reason: impl Into<String>) -> crate::Error {
    ares_vulkan::Error::Unsupported { device: device.info().name.clone(), reason: reason.into() }
        .into()
}

pub(super) fn vk_expert_shape(s: &ExpertShape) -> ares_vulkan::ExpertShape {
    ares_vulkan::ExpertShape {
        n_embd: s.n_embd,
        n_ff: s.n_ff,
        n_experts: s.n_experts,
        top_k: s.top_k,
        gate_ty: s.gate_ty,
        down_ty: s.down_ty,
    }
}

fn vk_choice(c: ExpertChoice) -> ares_vulkan::ExpertChoice {
    ares_vulkan::ExpertChoice {
        gate_up_w4: c.gate_up_w4,
        down_rows: c.down_rows,
        measured: c.measured,
        gate_up_us: c.gate_up_us,
        down_us: c.down_us,
    }
}

fn choice_back(c: ares_vulkan::ExpertChoice) -> ExpertChoice {
    ExpertChoice {
        gate_up_w4: c.gate_up_w4,
        down_rows: c.down_rows,
        measured: c.measured,
        gate_up_us: c.gate_up_us,
        down_us: c.down_us,
    }
}

fn vk_prune(p: &Prune) -> ares_vulkan::Prune {
    ares_vulkan::Prune {
        rule: match p.rule {
            PruneRule::Skip => ares_vulkan::PruneRule::Skip,
            PruneRule::Router => ares_vulkan::PruneRule::Router,
            PruneRule::Similar => ares_vulkan::PruneRule::Similar,
        },
        weights: match p.weights {
            PruneWeights::Keep => ares_vulkan::PruneWeights::Keep,
            PruneWeights::Renormalise => ares_vulkan::PruneWeights::Renormalise,
            PruneWeights::Scaled => ares_vulkan::PruneWeights::Scaled,
        },
        from_rank: p.from_rank,
        below_weight: p.below_weight,
        min_closeness: p.min_closeness,
    }
}

fn vk_prune_layer(l: &PruneLayer) -> ares_vulkan::PruneLayer {
    ares_vulkan::PruneLayer { cached: vk(l.cached), near: vk(l.near), near_count: l.near_count }
}

#[allow(clippy::too_many_arguments)]
impl crate::ExpertKernels<Vulkan> for ares_vulkan::ExpertKernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::ExpertKernels::load(device)?)
    }

    fn choice(&self, shape: &ExpertShape) -> ExpertChoice {
        choice_back(ares_vulkan::ExpertKernels::choice(self, &vk_expert_shape(shape)))
    }

    fn keep_choice(&self, shape: &ExpertShape, choice: ExpertChoice) {
        ares_vulkan::ExpertKernels::keep_choice(self, &vk_expert_shape(shape), vk_choice(choice))
    }

    fn measure(&self, shape: &ExpertShape, samples: &[ExpertSample<'_>]) -> Result<ExpertChoice> {
        let samples: Vec<ares_vulkan::ExpertSample<'_>> = samples
            .iter()
            .map(|s| ares_vulkan::ExpertSample { gate: s.gate, up: s.up, down: s.down })
            .collect();
        Ok(choice_back(ares_vulkan::ExpertKernels::measure(
            self,
            &vk_expert_shape(shape),
            &samples,
        )?))
    }

    fn hidden_order(&self, shape: &ExpertShape) -> u32 {
        ares_vulkan::ExpertKernels::hidden_order(self, &vk_expert_shape(shape))
    }

    /// Nothing: Vulkan prices no expert in RAM.
    fn price_in_ram_bytes(_shape: &ExpertShape) -> u64 {
        0
    }

    fn price_in_ram(&self, _shape: &ExpertShape) -> Result<InRamPrice> {
        Err(unsupported(
            self.device(),
            "the expert kernels read no experts where they lie in RAM on Vulkan (#214), so \
             there is no price of one",
        ))
    }

    unsafe fn route(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::ExpertKernels::route`, which the
        // Vulkan twin shares (so below for each method of its name).
        Ok(unsafe {
            ares_vulkan::ExpertKernels::route(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(router),
                vk(act),
                vk(logits),
                vk(slot_table),
                vk(record),
                n_rows,
                token,
            )
        }?)
    }

    unsafe fn route_sqrt_softplus(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
        _: u32,
        _: f32,
    ) -> Result<()> {
        Err(unsupported(
            self.device(),
            "the sqrt(softplus) router with bias is CUDA-only in this phase",
        ))
    }

    unsafe fn route_pruned(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
        prune: &Prune,
        layer: &PruneLayer,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::route_pruned(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(router),
                vk(act),
                vk(logits),
                vk(slot_table),
                vk(record),
                n_rows,
                token,
                &vk_prune(prune),
                &vk_prune_layer(layer),
            )
        }?)
    }

    unsafe fn logits(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::logits(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(router),
                vk(act),
                vk(logits),
                n_rows,
            )
        }?)
    }

    unsafe fn select(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        slot_table: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::select(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(logits),
                vk(slot_table),
                vk(record),
                n_rows,
                token,
            )
        }?)
    }

    unsafe fn predict(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        routers: &[DevicePtr],
        act: DevicePtr,
        logits: DevicePtr,
        lists: DevicePtr,
        list_bytes: u64,
        n_rows: u32,
        token: u32,
    ) -> Result<()> {
        let routers: Vec<ares_vulkan::DevicePtr> = routers.iter().map(|r| vk(*r)).collect();
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::predict(
                self,
                stream,
                &vk_expert_shape(shape),
                &routers,
                vk(act),
                vk(logits),
                vk(lists),
                list_bytes,
                n_rows,
                token,
            )
        }?)
    }

    unsafe fn present(
        &self,
        stream: &Stream,
        slot_table: DevicePtr,
        present: DevicePtr,
        n_experts: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::present(
                self,
                stream,
                vk(slot_table),
                vk(present),
                n_experts,
            )
        }?)
    }

    unsafe fn count_picks(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        record: DevicePtr,
        counts: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::count_picks(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(record),
                vk(counts),
                n_rows,
            )
        }?)
    }

    unsafe fn logits_rows(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        router: DevicePtr,
        act: DevicePtr,
        logits: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::logits_rows(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(router),
                vk(act),
                vk(logits),
                n_rows,
            )
        }?)
    }

    unsafe fn pick_rows(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::pick_rows(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(logits),
                vk(record),
                n_rows,
            )
        }?)
    }

    unsafe fn pick_rows_into(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        logits: DevicePtr,
        record: DevicePtr,
        n_rows: u32,
        row0: u32,
        record_rows: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::pick_rows_into(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(logits),
                vk(record),
                n_rows,
                row0,
                record_rows,
            )
        }?)
    }

    unsafe fn pick_rows_into_sqrt_softplus(
        &self,
        _stream: &Stream,
        _shape: &ExpertShape,
        _logits: DevicePtr,
        _bias: DevicePtr,
        _record: DevicePtr,
        _n_rows: u32,
        _row0: u32,
        _record_rows: u32,
        _route_scale: f32,
    ) -> Result<()> {
        Err(unsupported(self.device(), "the DeepSeek-V4.1 router's picks are not built on Vulkan"))
    }

    unsafe fn experts(
        &self,
        stream: &Stream,
        shape: &ExpertShape,
        pool: DevicePtr,
        slot_table: DevicePtr,
        far: Option<DevicePtr>,
        record: DevicePtr,
        act: DevicePtr,
        hidden: DevicePtr,
        out: DevicePtr,
        host: Option<DevicePtr>,
        n_rows: u32,
        groups: Option<u32>,
    ) -> Result<()> {
        if far.is_some() {
            return Err(unsupported(
                self.device(),
                "the expert kernels read no experts where they lie in RAM on Vulkan (#214)",
            ));
        }
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::ExpertKernels::experts(
                self,
                stream,
                &vk_expert_shape(shape),
                vk(pool),
                vk(slot_table),
                None,
                vk(record),
                vk(act),
                vk(hidden),
                vk(out),
                host.map(vk),
                n_rows,
                groups,
            )
        }?)
    }

    unsafe fn experts_clamped(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: DevicePtr,
        _: DevicePtr,
        _: Option<DevicePtr>,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: Option<DevicePtr>,
        _: u32,
        _: Option<u32>,
        _: f32,
    ) -> Result<()> {
        Err(unsupported(
            self.device(),
            "the clamped expert kernels (silu clamp of gate and up) are not built on Vulkan",
        ))
    }
}

/// The many-row expert kernels on Vulkan: not built. [`crate::ExpertRowKernels::load`] refuses
/// every device by name, so no value of this type exists; a Vulkan step runs the experts of a
/// prompt on the decode kernels.
#[derive(Clone, Debug)]
pub enum NoExpertRows {}

#[allow(clippy::too_many_arguments)]
impl crate::ExpertRowKernels<Vulkan> for NoExpertRows {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Err(unsupported(device, "the many-row expert kernels are not built on Vulkan"))
    }

    fn tile_for(shape: &ExpertShape, n_rows: u32) -> u32 {
        ares_cuda::ExpertRowKernels::tile_for(shape, n_rows)
    }

    unsafe fn plan_rows(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: u32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rows_gate_up(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rows_gate_up_clamped(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: f32,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rows_down(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rows_sum_add(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }

    unsafe fn rows_sum_fold(
        &self,
        _: &Stream,
        _: &ExpertShape,
        _: u32,
        _: DevicePtr,
        _: DevicePtr,
        _: DevicePtr,
    ) -> Result<()> {
        match *self {}
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::MixerKernels<Vulkan> for ares_vulkan::Q4Kernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Q4Kernels::load(device)?)
    }

    /// Never: Vulkan's fused read (`ares_vulkan::Q4Kernels::fused_read_fits`) is a first
    /// version, two to five times slower than the separate kernels on every device measured
    /// (`docs/dev/experiments/vulkan-mixture-kernels.md`), so a read runs those.
    fn reads_fused(&self, _hc: u32, _n: u32, _rank: u32, _matrices: &[GgmlType]) -> bool {
        false
    }

    fn read_partials(rows: u32, hc: u32, rank: u32) -> u64 {
        ares_cuda::Q4Kernels::read_partials(rows, hc, rank)
    }

    fn read_flags(rows: u32, n: u32) -> u32 {
        ares_cuda::Q4Kernels::read_flags(rows, n)
    }

    unsafe fn stream_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: the caller keeps the contract of `ares_cuda::Q4Kernels::stream_norm`, which
        // the Vulkan twin shares (so below for each method of its name).
        Ok(unsafe {
            ares_vulkan::Q4Kernels::stream_norm(
                self,
                stream,
                vk(r),
                vk(norm),
                vk(xn),
                rows,
                hc,
                n,
                eps,
            )
        }?)
    }

    unsafe fn stream_write(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::stream_write(
                self,
                stream,
                vk(r),
                vk(block_out),
                vk(inj),
                rows,
                hc,
                n,
            )
        }?)
    }

    unsafe fn stream_write_norm(
        &self,
        stream: &Stream,
        r: DevicePtr,
        block_out: DevicePtr,
        inj: DevicePtr,
        norm: DevicePtr,
        xn: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::stream_write_norm(
                self,
                stream,
                vk(r),
                vk(block_out),
                vk(inj),
                vk(norm),
                vk(xn),
                rows,
                hc,
                n,
                eps,
            )
        }?)
    }

    unsafe fn squash(
        &self,
        stream: &Stream,
        down: DevicePtr,
        lo: DevicePtr,
        n_values: u32,
        hc: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe { ares_vulkan::Q4Kernels::squash(self, stream, vk(down), vk(lo), n_values, hc) }?)
    }

    unsafe fn gate_scale(
        &self,
        stream: &Stream,
        y: DevicePtr,
        s: DevicePtr,
        out: DevicePtr,
        rows: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::gate_scale(self, stream, vk(y), vk(s), vk(out), rows, n)
        }?)
    }

    unsafe fn mix_quant(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        gate: DevicePtr,
        act: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
    ) -> Result<()> {
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::mix_quant(self, stream, vk(xn), vk(gate), vk(act), rows, hc, n)
        }?)
    }

    unsafe fn read_down(
        &self,
        stream: &Stream,
        r_src: DevicePtr,
        r_dst: DevicePtr,
        write: Option<ReadWrite>,
        norm: Option<(DevicePtr, DevicePtr, MixerMatrix, Option<MixerMatrix>)>,
        partials: DevicePtr,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
        eps: f32,
    ) -> Result<()> {
        if write.is_some_and(|w| w.peers.is_some()) {
            return Err(no_peer(self));
        }
        let write = write.map(|w| ares_vulkan::ReadWrite { own: w.own.map(vk), inj: vk(w.inj) });
        let norm = norm.map(|(weights, xn, down, inject)| {
            (vk(weights), vk(xn), vk_matrix(down), inject.map(vk_matrix))
        });
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::read_down(
                self,
                stream,
                vk(r_src),
                vk(r_dst),
                write,
                norm,
                vk(partials),
                rows,
                hc,
                n,
                rank,
                eps,
            )
        }?)
    }

    unsafe fn read_up(
        &self,
        stream: &Stream,
        xn: DevicePtr,
        partials: DevicePtr,
        up: MixerMatrix,
        act: DevicePtr,
        inj: Option<DevicePtr>,
        peers: Option<Departures>,
        rows: u32,
        hc: u32,
        n: u32,
        rank: u32,
    ) -> Result<()> {
        if peers.is_some() {
            return Err(no_peer(self));
        }
        // SAFETY: as above.
        Ok(unsafe {
            ares_vulkan::Q4Kernels::read_up(
                self,
                stream,
                vk(xn),
                vk(partials),
                vk_matrix(up),
                vk(act),
                inj.map(vk),
                rows,
                hc,
                n,
                rank,
            )
        }?)
    }
}

fn vk_matrix(m: MixerMatrix) -> ares_vulkan::MixerMatrix {
    ares_vulkan::MixerMatrix { ptr: vk(m.ptr), ty: m.ty }
}

/// A read's exchange with a peer device needs a route into its memory, which Vulkan does not
/// have.
fn no_peer(kernels: &ares_vulkan::Q4Kernels) -> crate::Error {
    unsupported(
        kernels.device(),
        "a read that exchanges with a peer device needs a route into the peer's memory, which \
         Vulkan does not have",
    )
}

/// The exchange of two devices on every layer needs a route into the peer's memory that a
/// kernel writes and polls; Vulkan has none (`docs/dev/architecture/vulkan.md`, the mesh).
fn no_exchange(kernels: &ares_vulkan::Q4Kernels) -> crate::Error {
    unsupported(
        kernels.device(),
        "the exchange of two devices on every layer (swap, route_split, route_recv) needs a \
         route into the peer's memory, which Vulkan does not have",
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
impl crate::ExchangeKernels<Vulkan> for ares_vulkan::Q4Kernels {
    fn load(device: &ares_vulkan::Device) -> Result<Self> {
        Ok(ares_vulkan::Q4Kernels::load(device)?)
    }

    unsafe fn swap(
        &self,
        _stream: &Stream,
        _push: Option<(Option<DevicePtr>, Option<DevicePtr>, Option<DevicePtr>, Departure)>,
        _wait: Option<(DevicePtr, u32, u32)>,
        _gate: Option<(DevicePtr, DevicePtr, DevicePtr)>,
        _zero: Option<DevicePtr>,
        _rows: u32,
        _n: u32,
    ) -> Result<()> {
        Err(no_exchange(self))
    }

    unsafe fn route_split(
        &self,
        _stream: &Stream,
        _record: DevicePtr,
        _owner: DevicePtr,
        _own: DevicePtr,
        _peers: Departures,
        _zero: Option<(DevicePtr, u32)>,
        _cap: u32,
    ) -> Result<()> {
        Err(no_exchange(self))
    }

    unsafe fn route_recv(
        &self,
        _stream: &Stream,
        _arrival: Arrival,
        _slot_table: DevicePtr,
        _cap: u32,
    ) -> Result<()> {
        Err(no_exchange(self))
    }

    unsafe fn relay(
        &self,
        _stream: &Stream,
        _from: Arrival,
        _to: Departure,
        _n_flags: u32,
        _bytes: u64,
    ) -> Result<()> {
        Err(no_exchange(self))
    }
}
