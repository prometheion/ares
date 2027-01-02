//! How the runtime's device threads open their parts: each thread opens its
//! own part through the stages of `open.rs` and meets the others twice
//! ([`Meeting`]): the plan of the expert store needs every device's room, and
//! the store needs every device's slots. The last to arrive at the second
//! meeting builds the store, the loans of wide steps and passes, and the
//! [`Flow`] the threads share; each part then learns where its experts are and
//! where its peer receives.

use std::sync::{Arc, Mutex};

use ares_core::Ledger;
use ares_gpu::{ENTRY_CELLS, MAX_BATCH};
use ares_runtime::expert_store::{
    Balanced, ExpertPool, ExpertStore, HostRegion, PIECE, Place, RamShrink, Serve, SlotMemory,
    Slots, StoreError, StorePlan, VRAM_PIECE, VramShrink,
};
use ares_runtime::{DeviceContext, DeviceModel, Model, ModelError, PinnedRam};

use super::super::board::Board;
use super::super::feed::{
    MtpExperts, build_store, cpu_pool, decide_in_ram, device_slots, expert_map, places,
    price_in_ram, reader_block,
};
use super::super::flow::{Flow, Routing};
use super::super::invalid;
use super::super::misses::SpanPicks;
use super::super::mtp::MtpBlock;
use super::super::ngram::{self, NgramFeed};
use super::super::open::{self, PartReport, Peer};
use super::super::part::{ExpertAt, Frame, Options, Part, PartShape, PassSizes, Pieces};
use super::super::placement::PartPlan;
use super::super::prune::PruneMask;
use super::super::resume::Resume;
use super::device::MixtureDevice;
use super::{Mixture, block_of, pass, widest_rows};
use crate::blocks::far::{FarPool, FarPools, FarTotals};
use crate::mixture::backend::prelude::*;
use crate::pipeline::away::{Away, AwayReport, DraftHead};
use crate::pipeline::meeting::Meeting;
use crate::pipeline::{BlockResidual, Tensors};
use crate::vision::TowerAt;
use ares_gpu::Cuda;

/// What the parts hand each other while they open.
pub(super) struct Build<B: MixtureGpu = Cuda> {
    /// Per part: the VRAM it has left for slots after its dense parts and the
    /// store's tables, what it tells its peer, and its route records.
    room: Vec<u64>,
    /// Per device: of the room, what is free now (the rest is what the other models' tiers
    /// hold above their hot sets, which the slots take as it comes free).
    now: Vec<u64>,
    peers: Vec<Peer>,
    boards: Vec<Option<Arc<Board<B>>>>,
    /// Per part: its device, which the pools of slots of the others let write
    /// into their memory while it is lent.
    devices: Vec<Option<B::Device>>,
    plan: Option<PlanBox>,
    slots: Vec<Option<Slots<B>>>,
    places: Vec<Vec<ExpertAt>>,
    /// Per part: the expert slots it has in VRAM, and their bytes.
    layer_slots: Vec<Vec<usize>>,
    slot_bytes: Vec<u64>,
    flow: Option<Arc<Flow<B>>>,
    /// Whether a part holds the MTP block, and where its experts are.
    mtp: bool,
    mtp_place: Option<ExpertAt>,
    /// What the tiers hold, for the routers' pruning.
    prune_mask: Option<Arc<PruneMask<B>>>,
    /// Per part: the bytes of VRAM a step wider than its own scratch runs on,
    /// where the expert slots of its device lend them, and where its input of
    /// a half block lies in them; the multiprocessors of its device and the planner's
    /// configuration its frame is sized for (`MixtureGpu::frame_plan`); the rows
    /// of the widest step, as far as the slots can lend for it.
    lent: Vec<u64>,
    lent_at: Vec<Option<Pieces>>,
    lent_raw: Vec<u64>,
    /// Per part: the bytes each piece of its loan holds, and what each pool of its device can
    /// lend (what the scratch was laid out in).
    lent_pieces: Vec<Vec<u64>>,
    lendable: Vec<Vec<u64>>,
    /// Per part: the most bytes of each piece that a loan takes, the lent steps' or a pass's:
    /// what the tier keeps when it gives VRAM back to the device.
    kept: Vec<Vec<u64>>,
    plans: Vec<Option<(u32, B::PlanConfig)>>,
    lone_rows: u32,
    /// The most rows of a prompt read layer by layer (0: none).
    pass_rows: u32,
    /// The most rows of a micro-batch of a prompt read layer by layer: the parts' own rows,
    /// or more where the expert slots lend the scratch of wider micro-batches for the pass.
    pass_micro: u32,
    pass_sizes: Vec<PassSizes>,
    /// Per part: the K and V of its attention layers beyond VRAM, if any.
    far: Vec<Option<Arc<Mutex<FarPool>>>>,
    /// The K and V of the MTP block beyond VRAM, if any: the flow locks its
    /// pieces with the parts'.
    mtp_far: Option<Arc<Mutex<FarPool>>>,
    /// Per part: the counters of its copies of far blocks, if any.
    far_totals: Vec<Option<FarTotals<B>>>,
}

impl<B: MixtureGpu> Build<B> {
    /// What the parts of `n` devices have handed each other before any has
    /// arrived.
    pub(super) fn new(n: usize) -> Self {
        Self {
            room: vec![0; n],
            now: vec![0; n],
            peers: vec![Peer::default(); n],
            boards: vec![None; n],
            devices: vec![None; n],
            plan: None,
            slots: (0..n).map(|_| None).collect(),
            places: vec![Vec::new(); n],
            layer_slots: vec![Vec::new(); n],
            slot_bytes: vec![0; n],
            flow: None,
            mtp: false,
            mtp_place: None,
            prune_mask: None,
            lent: vec![0; n],
            lent_at: vec![None; n],
            lent_raw: vec![0; n],
            lent_pieces: vec![Vec::new(); n],
            lendable: vec![Vec::new(); n],
            kept: vec![Vec::new(); n],
            plans: vec![None; n],
            lone_rows: 0,
            pass_rows: 0,
            pass_micro: 0,
            pass_sizes: Vec::new(),
            far: vec![None; n],
            mtp_far: None,
            far_totals: (0..n).map(|_| None).collect(),
        }
    }
}

/// The plan of the expert store and what it was made from.
struct PlanBox {
    plan: StorePlan,
    map: ares_io::ExpertMap,
    reader: ares_io::Reader,
    /// The bytes of the RAM tier that are locked at the start.
    ram_start: u64,
}

impl<B: MixtureGpu> Mixture<B> {
    /// Opens the part of the device thread `cx` is of, the parts of the other
    /// devices at the same time on their threads.
    pub(super) fn open_part(
        &self,
        mut cx: DeviceContext<'_, B>,
    ) -> Result<Box<dyn DeviceModel<B>>, ModelError> {
        self.check_setup(&cx)?;
        let mut part_options = self.opts.part.clone();
        part_options.lora = self.lora_set.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (c, o) = (&self.shape, &part_options);
        let (index, n) = (cx.index, self.placement.n_devices());
        let tower = self.open_tower(&mut cx)?;
        let weights = self.tensors().map_err(|e| invalid(e.to_string()))?;
        let mut part = open::open_part::<B>(
            self.architecture.name,
            c,
            &weights,
            o,
            &self.placement,
            index,
            cx.device,
            cx.ledger,
            &self.rows,
        )?;
        // The K and V of the pages beyond VRAM: host memory the store's flow
        // locks as the pages come into use.
        let far = part.open_far(cx.ram)?.map(|pool| Arc::new(Mutex::new(pool)));
        // The drafters, next to the part that holds the head: before the
        // room for slots is counted, their weights and rings are taken from
        // the experts'.
        let mut block = self.open_mtp(&mut part, index, &mut cx)?;
        let mtp_far = match &mut block {
            Some(block) => block.open_far(cx.ram)?.map(|pool| Arc::new(Mutex::new(pool))),
            None => None,
        };
        let dflash_embedding = self.open_dflash(&mut part, index, &mut cx, &weights)?;

        // The room each device has left decides the slots of the store, with what the tiers of
        // the other models in the pool of the process's expert tiers hold there above their
        // hot sets (`ares_runtime::expert_store::ExpertPool`): the slots' range is planned for
        // it, its memory is taken as they give it up. Free now is what the slots start with.
        let now = open::slot_room(cx.ledger.free(), &self.layout, c, &self.opts);
        let obtainable = match <B as SlotMemory>::PIECES {
            true => ExpertPool::system().above_floors(Place::Device(cx.device.ordinal())),
            false => 0,
        };
        let room = open::slot_room(cx.ledger.free() + obtainable, &self.layout, c, &self.opts);
        if let Some(tensor) = &self.placement.tensor {
            part.take_route(tensor.route_of(index))?;
        }
        let (peer, board, holds_mtp) = (Peer::of(&part), part.board(), block.is_some());
        let lent = part.lent_bytes();
        let far_totals = part.far_totals();
        let plan = (B::multiprocessors(cx.device), B::frame_plan(cx.device)?);
        self.meeting.meet(
            n,
            |build| {
                build.lent[index] = lent;
                build.far[index] = far.clone();
                build.far_totals[index] = far_totals.clone();
                if mtp_far.is_some() {
                    build.mtp_far = mtp_far.clone();
                }
                build.plans[index] = Some(plan);
                build.room[index] = room;
                build.now[index] = now;
                build.peers[index] = peer;
                build.boards[index] = Some(board);
                build.devices[index] = Some(cx.device.clone());
                build.mtp |= holds_mtp;
                Ok(())
            },
            |build| self.plan_store(build, cx.ram),
        )?;

        // The slots of this device; the last to arrive builds the store.
        let (pools, devices, now) = {
            let build = self.meeting.lock();
            let planned = build.value.plan.as_ref().ok_or_else(|| invalid("no plan was made"))?;
            let devices: Vec<B::Device> = build.value.devices.iter().flatten().cloned().collect();
            let now = match build.value.now[index] < build.value.room[index] {
                true => build.value.now[index],
                false => u64::MAX,
            };
            (planned.plan.device_pools(index), devices, now)
        };
        let mut pinned = Ledger::new("pinned RAM (booked by the engine)", u64::MAX / 2);
        let rows = o.max_rows.min(MAX_BATCH);
        let layout = &self.layout;
        let slots = device_slots::<B>(
            cx.device,
            &devices,
            cx.ledger,
            &mut pinned,
            &pools,
            layout,
            self.opts.serve,
            rows,
            now,
        )?;
        self.meeting.meet(
            n,
            |build| {
                build.slots[index] = Some(slots);
                Ok(())
            },
            |build| self.build_flow(build, cx.ram, cx.device),
        )?;

        // This part learns where its experts are, and its peers' ports.
        let (flow, places, lendable, mask, peers, slots, layer_slots) = {
            let build = self.meeting.lock();
            let build = &build.value;
            if let Some(block) = &mut block {
                let at = build.mtp_place.ok_or_else(|| invalid("the MTP block has no slots"))?;
                block.set_experts(at)?;
            }
            let _ = self.lone_rows.set(build.lone_rows);
            let _ = self.pass_span.set(build.pass_rows);
            // Every device on every layer: what each tells the others.
            let peers: Option<Vec<Peer>> = self.placement.tensor.is_some().then(|| {
                (0..n)
                    .map(|d| {
                        let lent =
                            build.lent_at[d].as_ref().map(|at| at.address(build.lent_raw[d]));
                        Peer { lent, ..build.peers[d].clone() }
                    })
                    .collect()
            });
            (
                build.flow.clone().ok_or_else(|| invalid("no flow was made"))?,
                build.places[index].clone(),
                build.lendable[index].clone(),
                build.prune_mask.clone(),
                peers,
                build.slot_bytes[index],
                build.layer_slots[index].clone(),
            )
        };
        part.set_experts(places)?;
        if flow.pass_rows > 0 {
            if !part.takes_passes() {
                return Err(invalid("a part cannot read prompts layer by layer"));
            }
            part.prepare_passes()?;
        }
        let plan = self.placement.part(c, index);
        let PartPlan { role, first, shares, head, peers: n_peers } = plan;
        let shape = PartShape { role, first, shares, head, peers: n_peers };
        // The scratch of a step wider than the own rows is laid out for the rows the slots
        // can lend it for, which a prompt read layer by layer may take for its micro-batches.
        let lent_rows = self.lone_rows.get().copied().unwrap_or_else(|| self.max_rows());
        part.lend_rows(c, &shape, lent_rows, &lendable)?;
        if let Some(mask) = mask {
            part.set_prune_mask(mask);
        }
        if let Some(peers) = peers {
            open::connect(&mut part, &self.placement, c, index, &peers)?;
        }
        let mut report = PartReport::of(&part, index, slots, layer_slots, cx.ledger);
        report.tower_attention = tower.as_ref().map(TowerAt::attention_note);
        self.reports.lock().unwrap_or_else(|e| e.into_inner()).push(report);
        self.note_lora_part(&part)?;
        // The checkpoints of this device: what the model said it keeps of a
        // sequence here is what it copies.
        let feeds = part.ngram_layer().map_or(0, |_| ngram::saved_bytes(c.lookup.as_ref()));
        let resume = Resume::open(cx.device, cx.ram, cx.checkpoints, &part, block.as_ref(), feeds)?;
        if resume.bytes() != self.declared[index].checkpoint {
            return Err(invalid(format!(
                "a checkpoint of device part {index} takes {} bytes; the model declared {}",
                resume.bytes(),
                self.declared[index].checkpoint
            )));
        }
        let routing = Routing::of(&self.placement, c, index);
        // The host's copy of a pass's picks, for the part that routes: taken here, for the
        // widest pass, since a pass runs inside a step.
        let picks = (flow.pass_rows > 0 && routing.mixer.is_none())
            .then(|| SpanPicks::new(cx.device, flow.pass_rows, flow.top_k).map(Arc::new))
            .transpose()?;
        let mut device = MixtureDevice::new(
            self,
            index,
            part,
            flow,
            routing,
            resume,
            tower,
            block,
            dflash_embedding,
        );
        device.picks = picks;
        device.open_exit(cx.device)?;
        Ok(Box::new(device))
    }

    /// An error when the runtime was set up for other slots, pages or rows
    /// than the model.
    fn check_setup(&self, cx: &DeviceContext<'_, B>) -> Result<(), ModelError> {
        let o = &self.opts.part;
        let rows = o.max_rows.max(self.opts.pass_rows);
        if cx.max_slots != o.max_slots
            || cx.pages != o.pages()
            || cx.table_stride != o.table_stride()
            || cx.cells_per_page != ENTRY_CELLS
            || cx.max_rows != rows
        {
            return Err(invalid(format!(
                "the runtime was set up for {} slots, {} pages of {} cells, tables of {} \
                 entries and steps of {} rows; the model for {}, {}, {ENTRY_CELLS}, {} and {rows}",
                cx.max_slots,
                cx.pages,
                cx.cells_per_page,
                cx.table_stride,
                cx.max_rows,
                o.max_slots,
                o.pages(),
                o.table_stride(),
            )));
        }
        Ok(())
    }

    /// The image tower, on the part that runs it, before the part and its
    /// expert slots take what is left of the device.
    fn open_tower(&self, cx: &mut DeviceContext<'_, B>) -> Result<Option<TowerAt<B>>, ModelError> {
        match &self.text.projector {
            Some((projector, device)) if *device == cx.index => {
                cx.ledger.reserve("image tower", projector.vram_bytes())?;
                let tower = projector
                    .load::<B>(cx.device, cx.kernels)
                    .map_err(|e| invalid(format!("the image tower: {e}")))?;
                Ok(Some(tower))
            }
            _ => Ok(None),
        }
    }

    /// The MTP block, on the part that holds the head.
    fn open_mtp(
        &self,
        part: &mut Part<B>,
        index: usize,
        cx: &mut DeviceContext<'_, B>,
    ) -> Result<Option<MtpBlock<B>>, ModelError> {
        let (Some(draft), Some(output)) = (&self.mtp, part.output()) else { return Ok(None) };
        if index != self.head_device() {
            return Ok(None);
        }
        let c = &self.shape;
        let head =
            block_of(self.architecture, draft, &self.gguf).map_err(|e| invalid(e.to_string()))?;
        let block = MtpBlock::open(
            self.architecture.name,
            c,
            &head,
            &self.opts.part,
            index,
            output,
            part.head_tokens(),
            &self.view,
            self.rows.clone(),
            self.mtp_watch.clone(),
            cx.device,
            cx.ledger,
        )?;
        if head.residual == BlockResidual::Plain {
            part.leave_states();
        }
        *self.mtp_report.lock().unwrap_or_else(|e| e.into_inner()) = Some(block.report());
        Ok(Some(block))
    }

    /// The DFlash drafter, on the part that holds the head or on the drafter's
    /// own device, which that part drives; the embedding rows of its newest
    /// tokens.
    fn open_dflash(
        &self,
        part: &mut Part<B>,
        index: usize,
        cx: &mut DeviceContext<'_, B>,
        weights: &Tensors<'_>,
    ) -> Result<Option<Arc<crate::blocks::rows::HostTable>>, ModelError> {
        let Some(file) = &self.dflash else { return Ok(None) };
        let layers: Vec<usize> =
            file.config.target_layers.iter().map(|layer| *layer as usize).collect();
        part.open_taps(&self.placement, &layers, index, self.dflash_tap, cx.device, cx.ledger)?;
        if index != self.head_device() {
            return Ok(None);
        }
        let c = &self.shape;
        let mut mask = vec![0f32; c.n_embd];
        self.rows.decode(file.config.mask_token, &mut mask)?;
        let away = match &self.draft_device {
            Some(on) => {
                let (to, back) = crate::pipeline::dflash::Hooks::<B>::away_values(
                    &file.config,
                    ares_gpu::MAX_BATCH,
                    cx.max_slots,
                );
                let mut away = Away::open(cx.device, on, to, back)?;
                let head = DraftHead::upload(on, &mut away.ledger, weights.head(), &self.view)?;
                Some((away, head))
            }
            None => None,
        };
        part.open_dflash(
            file,
            cx.device,
            cx.ledger,
            cx.max_slots,
            c.n_layer(),
            c.n_vocab,
            self.view.rows,
            mask,
            self.dflash_tap,
            away,
        )?;
        if let Some(away) = part.dflash_away() {
            *self.away_report.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(AwayReport::of(away));
        }
        Ok(Some(self.rows.clone()))
    }

    /// The plan of the expert store, by the last part to arrive at the first
    /// meeting: the slots each device's room holds (its experts and a 64th
    /// more, or the MTP block's too), the tier in RAM the engine's limit
    /// leaves, and the transit of wide steps.
    fn plan_store(&self, build: &mut Build<B>, ram: &PinnedRam) -> Result<(), ModelError> {
        let hosts: Vec<_> = build.devices.iter().flatten().map(|d| d.host()).collect();
        super::super::feed::one_tier_reachable(&hosts)?;
        let (c, layout) = (&self.shape, &self.layout);
        let vram = layout.slot_vram(&self.placement, &build.room);
        let reader =
            super::super::feed::reader(&self.gguf, self.mtp.as_deref(), &self.opts.copies)?;
        let head = self
            .mtp
            .as_ref()
            .map(|draft| block_of(self.architecture, draft, &self.gguf))
            .transpose()
            .map_err(|e| invalid(e.to_string()))?;
        let mtp_experts =
            head.as_deref().map(|block| MtpExperts { block, device: self.head_device() });
        let weights = self.tensors().map_err(|e| invalid(e.to_string()))?;
        let map = expert_map(&self.gguf, &weights, layout.per_layer, mtp_experts.as_ref());
        // The tier is planned for all it can ever hold, what the limit
        // leaves and the experts without a slot in VRAM can use, and
        // starts with what it may hold now. Staging is sized for the
        // tier as it starts.
        let block = reader_block(&reader);
        let reach = ram.obtainable_experts().min(layout.ram_wanted(&self.placement, &vram, block));
        ram.want_experts(reach, 0);
        let ram_start = ram.experts_allowance().min(reach);
        let mut config = open::store_config(
            c,
            &self.opts,
            layout,
            &self.placement,
            &reader,
            vram,
            (ram_start, ram.experts_visible_most().unwrap_or(u64::MAX)),
            &build.room,
            build
                .devices
                .iter()
                .map(|d| d.as_ref().map_or(u64::MAX, ares_gpu::Device::max_buffer_bytes))
                .collect(),
        );
        config.ram_bytes = reach;
        config.ram_piece = self.opts.ram_piece.unwrap_or(PIECE) as u64;
        let plan = StorePlan::new(config, &map, &reader, &layout.specs, None).map_err(|e| {
            // With every device on every layer each holds a share of the
            // experts of every layer, and every one of those needs its slots.
            let shared = self.placement.tensor.is_some()
                && matches!(e, StoreError::Plan(ref text) if text.starts_with("device"));
            invalid(if shared {
                format!(
                    "{e}. Every device holds a share of the experts of each of the {} layers; \
                     with the layers split between the devices (--split layer) each holds the \
                     slots of its own layers only",
                    c.n_layer()
                )
            } else {
                e.to_string()
            })
        })?;
        if let Some(log) = &self.log {
            let ordinals: Vec<Option<u32>> =
                build.devices.iter().map(|d| d.as_ref().map(|d| d.ordinal())).collect();
            for line in buffer_lines(&plan, layout, &ordinals) {
                log(&line);
            }
        }
        build.plan = Some(PlanBox { plan, map, reader, ram_start });
        Ok(())
    }

    /// The store and the flow, by the last part to arrive at the second
    /// meeting, with what the parts learn of them: where their experts are,
    /// the loans of wide steps and passes, the pruning mask.
    fn build_flow(
        &self,
        build: &mut Build<B>,
        ram: &PinnedRam,
        device: &B::Device,
    ) -> Result<(), ModelError> {
        let (c, layout, n) = (&self.shape, &self.layout, self.placement.n_devices());
        let serve = self.opts.serve;
        let PlanBox { plan, map, reader, ram_start } =
            build.plan.take().ok_or_else(|| invalid("no plan was made"))?;
        let slots: Vec<Slots<B>> = build.slots.iter_mut().filter_map(Option::take).collect();
        for (d, bytes) in build.slot_bytes.iter_mut().enumerate().take(n) {
            *bytes = plan.vram_bytes(d);
        }
        let reach = plan.ram_bytes() as u64;
        let devices: Vec<B::Device> = build.devices.iter().flatten().cloned().collect();
        // Before the tier is page-locked: the probe's memory is booked under the same limit.
        let prices = price_in_ram::<B>(&devices, layout, self.opts.in_ram, serve, Some(ram))?;
        let tier = HostRegion::elastic(
            plan.ram_bytes(),
            ram_start as usize,
            ram.expert_pieces(device.host()),
        )
        .map_err(|e| invalid(e.to_string()))?;
        // Cores for the threads that drive the step: the conductor and
        // one for each device.
        let cpu = (serve != Serve::Stream)
            .then(|| cpu_pool(self.opts.cpu_workers, 1 + n).map(|pool| (pool, serve)))
            .transpose()?;
        let mut store = build_store(plan, layout, map, reader, slots, tier, cpu)?;
        let lines = decide_in_ram(&mut store, &devices, layout, self.opts.in_ram, &prices)?;
        if let Some(log) = &self.log {
            for line in &lines {
                log(line);
            }
        }
        if let Some(log) = &self.log
            && let Some(most) = ram.experts_visible_most().filter(|most| *most < reach)
            && !store.can_stage()
        {
            log(&ends_at_the_cap_line(most, reach));
        }
        let ram_fixed = store.ram_fixed_bytes();
        self.lend(build, &store)?;
        // The slots that the steps on lent VRAM take stay when the tier gives
        // VRAM back to the device.
        for (d, kept) in build.kept.iter().enumerate().take(n) {
            store.keep_for_loans(d, kept);
        }
        // Where the tiers lack a place for some expert a pass reads the drive, and the
        // conductor cuts a long prompt at the widest pass rather than in equal ones.
        let layers: Vec<usize> = layout.model_layers().collect();
        let n_experts = c.experts().count as u32;
        let placed = super::places_for_every_expert(&layers, layout.per_layer, n_experts, |at| {
            store.slots(at)
        });
        let _ = self.drive_passes.set(!placed);
        if let Some(log) = &self.log
            && build.pass_rows > 0
        {
            log(if placed {
                "the tiers hold a place for every expert: a prompt longer than a pass is read in \
                 passes of equal rows"
            } else {
                "the tiers lack a place for some experts: a prompt longer than a pass is read in \
                 the widest passes, the last one short"
            });
        }
        // What the micro-batches of a prompt read layer by layer run on: the parts' own
        // scratch, or VRAM the expert slots lend for the pass and give back after it (#409).
        if let Some(log) = &self.log
            && build.pass_rows > 0
        {
            let own = self.opts.part.own_rows();
            if build.pass_micro > own {
                log(&format!(
                    "a prompt read layer by layer runs micro-batches of up to {} rows on VRAM the \
                     expert slots lend for the pass, beside steps of {own} rows in the parts' own \
                     memory",
                    build.pass_micro
                ));
            } else if self.opts.part.max_rows > own {
                log(&format!(
                    "the expert slots cannot lend the scratch of micro-batches wider than {own} \
                     rows beside the rows of a prompt read layer by layer: its micro-batches take \
                     {own} rows"
                ));
            }
        }
        for d in 0..n {
            let PartPlan { first, shares, .. } = self.placement.part(c, d);
            let layers = c.moe_range(first..first + shares.len());
            build.places[d] = places(&store, layers.clone(), layout, d);
            build.layer_slots[d] =
                layers.map(|l| store.slots(layout.store_layer(d, l)).0).collect();
        }
        let boards = build
            .boards
            .iter()
            .map(|b| b.clone().ok_or_else(|| invalid("a part has no route records")))
            .collect::<Result<Vec<_>, _>>()?;
        if self.mtp.is_some() {
            let (device, pool) = store.place(0);
            let slots = store.device(device);
            build.mtp_place = Some(ExpertAt {
                table: slots.table(0),
                pool: slots.pool(pool).0,
                // A drafter's links leave out what VRAM does not hold.
                far: None,
                host: slots.host_share(0),
            });
        }
        let (mut feed, mask) =
            open::open_feed(store, boards, &self.placement, layout, c, &self.opts, device)?;
        feed.set_log(self.log.clone());
        build.prune_mask = mask;
        let ordinals: Vec<u32> = build.devices.iter().flatten().map(|d| d.ordinal()).collect();
        // The tiers are the model's part of the pool of the process's expert tiers: the
        // watches over the machine's and the devices' memory divide what all the tiers may hold
        // by its rule.
        let seat = ExpertPool::system().join(&self.text.name, feed.store.slot_classes(&ordinals));
        feed.store.join_pool(seat.clone(), ordinals.clone());
        ram.join_pool(seat.clone());
        if let Some(log) = self.log.clone() {
            let (vram_log, balance_log) = (log.clone(), log.clone());
            let books = ram.clone();
            feed.store.on_shrink(Box::new(move |shrink| log(&shrink_line(&shrink, books.kept()))));
            let names = ordinals.clone();
            feed.store.on_vram_shrink(Box::new(move |shrink| {
                vram_log(&vram_shrink_line(&shrink, names.get(shrink.device).copied()))
            }));
            let names = ordinals.clone();
            let model_layers = layout.model_layers.clone();
            let (base, per_layer) = (layout.base, layout.per_layer);
            feed.store.on_balance(Box::new(move |moved| {
                balance_log(&balance_line(
                    &moved,
                    names.get(moved.device).copied(),
                    &model_layers,
                    base,
                    per_layer,
                ))
            }));
        }
        if build.mtp {
            feed.set_mtp();
            feed.fill_mtp()?;
        }
        let o = &self.opts.part;
        let io_cpus = feed.store.io_cpus().to_vec();
        let widest = self.opts.pass_rows.max(o.max_rows);
        let ngram = NgramFeed::open(
            (&self.gguf, &self.opts.copies),
            c,
            self.opts.row_cache,
            widest,
            o.max_slots,
            &io_cpus,
        )?;
        let used = c.experts().used as u32;
        let mut flow = Flow {
            lent: build.lent_pieces.clone(),
            lent_at: build.lent_at.clone(),
            pass_rows: build.pass_rows,
            pass_sizes: std::mem::take(&mut build.pass_sizes),
            far: FarPools::new(
                build.far.iter().flatten().chain(&build.mtp_far).cloned().collect(),
                ram.clone(),
            ),
            far_totals: build.far_totals.iter().flatten().cloned().collect(),
            ordinals,
            log: self.log.clone(),
            seat: Some(seat),
            worker_lag: self.opts.worker_lag,
            by_layers: self.placement.tensor.is_none(),
            hand_over: self.opts.hand_over,
            ..Flow::new(feed, ngram, n, self.opts.stall, o.own_rows(), used, ram.clone())
        };
        flow.pass_micro = build.pass_micro.max(o.own_rows());
        flow.books_settled();
        let flow = Arc::new(flow);
        // The tier of experts gives VRAM back when other programs need the
        // devices' memory.
        let weak: std::sync::Weak<dyn ares_runtime::vram::VramUser> = Arc::downgrade(&flow) as _;
        ares_runtime::vram::VramWatch::system().admit(weak);
        let _ = self.flow.set(flow.clone());
        self.usage.attach(&flow, layout, &self.placement);
        // From here on the tier follows what it is allowed: its
        // staging slots are the part it never gives up.
        ram.want_experts(reach, ram_fixed);
        let follower = Arc::downgrade(&flow);
        ram.on_experts(move |ram, allowance| {
            if let Some(flow) = follower.upgrade() {
                flow.follow_ram(ram, allowance);
            }
        });
        build.flow = Some(flow);
        Ok(())
    }

    /// What the expert slots of `store` lend: the rows of the widest step a
    /// prompt read alone takes (the rows the parts were opened for, or the
    /// most below them, in multiples of `ROW_GRAIN`, whose scratch every
    /// device's slots can lend, laid out in a piece of each of its pools; the
    /// plan's estimate may hold more) and where each device's slots lend it
    /// (always the same slots); and the widest prompt read layer by layer, its
    /// kept rows in what every device's slots can lend, its micro-batches of
    /// the own rows or, where that costs the pass no rows, of as many rows as
    /// the slots lend the scratch for (#409).
    fn lend(&self, build: &mut Build<B>, store: &ExpertStore<Slots<B>>) -> Result<(), ModelError> {
        let (c, o, n) = (&self.shape, &self.opts.part, self.placement.n_devices());
        let own = o.own_rows();
        for (d, lendable) in build.lendable.iter_mut().enumerate().take(n) {
            *lendable = store.lendable_pieces(d);
        }
        let lent_of = |build: &Build<B>, d: usize, rows: u32| {
            let PartPlan { role, first, shares, head, peers } = self.placement.part(c, d);
            let shape = PartShape { role, first, shares, head, peers };
            let opts = Options { max_rows: rows, own_rows: own, ..o.clone() };
            let (mp, plan) =
                build.plans[d].ok_or_else(|| invalid("a part of the runtime has not opened"))?;
            let frame = Frame::new_for(c, &opts, &shape, mp, &build.lendable[d], plan)?;
            Ok::<_, ModelError>(frame.lent_pieces().map(|pieces| (pieces, frame.lent_raw())))
        };
        let asked = if build.lent.iter().any(|b| *b > 0) { o.max_rows } else { own };
        let mut rows = widest_rows(own, asked, |rows| {
            let mut fits = true;
            for d in 0..n {
                fits &= lent_of(build, d, rows)?.is_some();
            }
            Ok::<bool, ModelError>(fits)
        })?;
        // Where K and V lie partly in host memory, beside a copy of every far
        // slot of a layer: what the loan of a pass at the longest context
        // holds of them.
        let far_entry = |d: usize| {
            build.far[d]
                .as_ref()
                .map_or(0, |far| far.lock().unwrap_or_else(|e| e.into_inner()).entry_bytes())
        };
        let far_slots = build
            .far
            .iter()
            .flatten()
            .map(|far| far.lock().unwrap_or_else(|e| e.into_inner()).slots())
            .max()
            .unwrap_or(0);
        build.pass_sizes = (0..n)
            .map(|d| {
                let role = self.placement.part(c, d).role;
                PassSizes::of::<B>(c, role, self.opts.part.pieces).with_far(far_entry(d))
            })
            .collect();
        // The scratch of a step wider than the own rows, as each device's slots lend it: what
        // the loan of a pass keeps at the end of each piece when its micro-batches are wider
        // than the own rows (#409), and what is left of each piece for the rows of the pass.
        let mut scratch: Vec<Vec<u64>> = Vec::with_capacity(n);
        let mut free: Vec<Vec<u64>> = build.lendable.clone();
        if rows > own {
            for (d, left) in free.iter_mut().enumerate().take(n) {
                let (pieces, _) = lent_of(build, d, rows)?
                    .ok_or_else(|| invalid("the slots lend less than they said"))?;
                let top = pass::scratch_top(store, d, &pieces)
                    .ok_or_else(|| invalid("the slots lend less than they said"))?;
                *left = left
                    .iter()
                    .enumerate()
                    .map(|(k, bytes)| bytes.saturating_sub(top.get(k).copied().unwrap_or(0)))
                    .collect();
                scratch.push(pieces);
            }
        }
        let mut pass_rows = match self.reads_layer_by_layer() {
            true => pass::pass_span(own, self.opts.pass_rows, |rows| {
                pass::pass_fits(&build.pass_sizes, &build.lendable, own, own, rows, far_slots)
            }),
            false => 0,
        };
        // Micro-batches wider than the own rows run on the scratch the slots lend, which
        // takes room from the loan of the pass's rows: it is lent only where the pass keeps
        // the rows it would have had with micro-batches of the own rows. Only a pass wider
        // than the lent scratch takes that width, and a pass of at most the own rows takes
        // the own width and borrows no top scratch; spans whose width is the own rows are
        // fitted in the full pieces the slots lend.
        let mut micro = own;
        if rows > own && pass_rows > rows {
            let wide = {
                let fits_span = |span: u32| {
                    let width = pass::micro_width(own, rows, span);
                    let pieces = if width > own { &free } else { &build.lendable };
                    pass::pass_fits(&build.pass_sizes, pieces, width, own, span, far_slots)
                };
                pass::pass_span(own, self.opts.pass_rows, fits_span)
            };
            if wide >= pass_rows {
                pass_rows = wide;
                micro = rows;
            } else {
                free = build.lendable.clone();
            }
        }
        build.pass_rows = if pass_rows > own { pass_rows } else { 0 };
        build.pass_micro = micro;
        // A part opened for prompts read layer by layer has a frame without the wide step's
        // far copy or max-row predictions on lent VRAM. Where no pass fits the loan, or no
        // pass takes the wide micro-batches, no step wider than the own rows runs on lent VRAM
        // either: nothing is laid out or kept for the scratch of one.
        if o.pass_rows > 0 && (build.pass_rows == 0 || micro == own) {
            rows = own;
            build.pass_micro = own;
            free = build.lendable.clone();
        }
        build.lone_rows = rows;
        // What a pass of the most rows takes of each piece, laid out without cuts; a cut adds
        // a chunk, so a piece more of each pool is kept beside it. With wider micro-batches
        // the loan keeps their scratch as well, at the end of each piece.
        for d in 0..n {
            let pass = match build.pass_rows {
                0 => Vec::new(),
                rows => pass::pass_held(
                    &build.pass_sizes[d],
                    &free[d],
                    pass::micro_width(own, micro, rows),
                    own,
                    rows,
                    far_slots,
                )
                .unwrap_or_default(),
            };
            let top = match micro > own {
                true => pass::scratch_top(store, d, &scratch[d]).unwrap_or_default(),
                false => Vec::new(),
            };
            build.kept[d] = (0..pass.len().max(top.len()))
                .map(|k| {
                    let bytes =
                        pass.get(k).copied().unwrap_or(0) + top.get(k).copied().unwrap_or(0);
                    if bytes > 0 { bytes + VRAM_PIECE } else { 0 }
                })
                .collect();
        }
        for d in 0..n {
            let (pieces, raw) = match rows > own {
                true => lent_of(build, d, rows)?
                    .ok_or_else(|| invalid("the slots lend less than they said"))?,
                false => (Vec::new(), 0),
            };
            for (k, bytes) in pieces.iter().enumerate() {
                match build.kept[d].get_mut(k) {
                    Some(kept) => *kept = (*kept).max(*bytes),
                    None => build.kept[d].push(*bytes),
                }
            }
            build.lent[d] = pieces.iter().sum();
            build.lent_raw[d] = raw;
            build.lent_at[d] = None;
            build.lent_pieces[d] = pieces.clone();
            if pieces.is_empty() {
                continue;
            }
            let loans = store
                .scratch_pieces_at(d, &pieces)
                .ok_or_else(|| invalid("the slots lend less than they said"))?;
            // Each piece starts in the layout where the pieces before it
            // end as the scratch was laid out: at what each pool can lend.
            let mut start = 0;
            let mut at = Vec::with_capacity(loans.len());
            let mut loans = loans.iter();
            for (piece, lendable) in pieces.iter().zip(&build.lendable[d]) {
                if *piece > 0 {
                    let loan = loans.next().ok_or_else(|| invalid("a piece without its loan"))?;
                    let (base, _) = store.device(d).pool(loan.pool);
                    at.push((start, base.offset(u64::from(loan.first) * loan.stride)));
                }
                start += lendable / 256 * 256;
            }
            build.lent_at[d] = Some(Pieces(at));
        }
        Ok(())
    }
}

/// The log lines of the buffers the expert slots of `plan` take where a device's largest buffer
/// cuts them (#322): the buffers of each such device, and each layer whose slots alone pass it
/// and that has fewer than the others of its device. `ordinals[d]` names device `d`.
fn buffer_lines(
    plan: &StorePlan,
    layout: &super::super::feed::Layout,
    ordinals: &[Option<u32>],
) -> Vec<String> {
    use ares_core::units::Bytes;
    let name = |d: usize| ordinals.get(d).copied().flatten().unwrap_or(d as u32);
    let mut lines = Vec::new();
    for (d, largest) in plan.config().largest_buffer.iter().enumerate() {
        let mut pools = plan.device_pools(d);
        if plan.transit_slots(d).0 > 0 {
            pools.pop();
        }
        let mut strides: Vec<u64> = pools.iter().map(|(stride, _)| *stride).collect();
        strides.dedup();
        if pools.len() == strides.len() {
            continue;
        }
        lines.push(format!(
            "device {}: the expert slots lie in {} buffers ({}), none larger than the device's \
             largest buffer of {}",
            name(d),
            pools.len(),
            pools
                .iter()
                .map(|(stride, slots)| Bytes(stride * u64::from(*slots)).to_string())
                .collect::<Vec<_>>()
                .join(", "),
            Bytes(*largest)
        ));
    }
    for cut in plan.vram_cut() {
        let spec = &layout.specs[cut.layer];
        let layer = layer_name(&layout.model_layers, layout.base, layout.per_layer, cut.layer);
        lines.push(format!(
            "device {}: {layer} has {} expert slots in VRAM, not the {} the others of the device \
             have: one buffer of {} holds no more of its slots of {}",
            name(spec.device),
            cut.slots,
            cut.wanted,
            Bytes(plan.config().largest_buffer(spec.device)),
            Bytes(spec.slot_bytes)
        ));
    }
    lines
}

/// The model layer named by a store layer of `layout`, or "the MTP block's layer".
fn layer_name(model_layers: &[usize], base: usize, per_layer: usize, at: usize) -> String {
    match at.checked_sub(base).and_then(|index| model_layers.get(index / per_layer.max(1))) {
        Some(layer) => format!("layer {layer}"),
        None => "the MTP block's layer".to_owned(),
    }
}

/// The log line of a shrink of the tier of experts in VRAM, on the device of
/// `ordinal`.
fn vram_shrink_line(shrink: &VramShrink, ordinal: Option<u32>) -> String {
    use ares_core::units::Bytes;
    let VramShrink { device, pieces, bytes, held, target, at_floor } = *shrink;
    let floor = if at_floor {
        "; it is at its floor (the slots each layer keeps and those the steps on lent VRAM take) \
         and keeps the rest"
    } else {
        ""
    };
    format!(
        "device {}: the expert slots gave {pieces} piece(s), {}, back to the device for other \
         programs: they hold {} and may hold {}{floor}",
        ordinal.unwrap_or(device as u32),
        Bytes(bytes),
        Bytes(held),
        Bytes(target),
    )
}

/// The log line of the expert slots moved between the layers of a device's VRAM by value per
/// byte (#211).
fn balance_line(
    moved: &Balanced,
    ordinal: Option<u32>,
    model_layers: &[usize],
    base: usize,
    per_layer: usize,
) -> String {
    let layers = |list: &[(usize, u64)]| {
        list.iter()
            .map(|(l, n)| format!("{n} of {}", layer_name(model_layers, base, per_layer, *l)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let by = match moved.prices {
        Some((upload, read)) => format!(
            "a pick from RAM at an upload of {:.0} us and one the RAM does not hold at a read of \
             {:.1} ms more",
            upload * 1e6,
            read * 1e3
        ),
        None => "the heat alone (the link was not timed yet)".to_owned(),
    };
    format!(
        "device {}: {} expert slot(s) moved between layers by value per byte, priced by {by}: \
         given up most by {}, taken most by {}",
        ordinal.unwrap_or(moved.device as u32),
        moved.moved,
        layers(&moved.gave),
        layers(&moved.took),
    )
}

/// The log line of a shrink of the tier of experts in RAM.
///
/// `kept` are the conversations of the prompt cache that rank above the tier: it gives way for them
/// (#246, #501).
fn shrink_line(shrink: &RamShrink, kept: ares_runtime::Kept) -> String {
    use ares_core::units::Bytes;
    let RamShrink { pieces, bytes, held, target, at_floor, visible, goes_on } = *shrink;
    let floor = if at_floor { "; it is at its floor and keeps the rest" } else { "" };
    let conversations = match (kept.far + kept.own, kept.conversations) {
        (0, _) => String::new(),
        (_, n) => format!(
            "; {n} conversation(s) of the prompt cache, {} tokens with {} in RAM, spare their next \
             turns more than the experts they displace cost, and stay",
            kept.cells,
            Bytes(kept.far + kept.own),
        ),
    };
    let to = match visible {
        true if goes_on => {
            "to what else the engine keeps in the memory the devices reach, whose cap is full \
             (its place in ordinary RAM is taken next)"
        }
        true => "to what else the engine keeps in the memory the devices reach, whose cap is full",
        false => "back to the machine",
    };
    format!(
        "the tier of experts in RAM gave {pieces} piece(s), {}, {to}: it holds {} and may hold \
         {}{floor}{conversations}",
        Bytes(bytes),
        Bytes(held),
        Bytes(target),
    )
}

/// The log line of a tier of experts that takes no ordinary RAM past the `most` bytes the devices
/// reach, though it can use `want`: it has no page-locked buffers for copies from there, because
/// they would take more than an eighth of the devices' part, or the cap became smaller after the
/// plan of the load, which does not know the staging, said it would ([`ExpertStore::can_stage`]).
fn ends_at_the_cap_line(most: u64, want: u64) -> String {
    use ares_core::units::Bytes;
    format!(
        "the tier of experts ends at the {} of RAM the devices reach, of the {} it can use, and \
         takes no ordinary RAM as the plan has it: it has no page-locked buffers for copies from \
         there (they would take more than an eighth of the devices' part, or the cap became \
         smaller after the plan). The other experts are read from the drive",
        Bytes(most),
        Bytes(want),
    )
}

/// The meeting of the parts of `n` devices while they open.
pub(super) fn meeting<B: MixtureGpu>(n: usize) -> Meeting<Build<B>> {
    Meeting::new(Build::new(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store layer named in a log line is the model's layer: through the layers with
    /// experts, and with the MTP block's layer ahead of the model's.
    #[test]
    fn a_store_layer_is_named_by_its_model_layer() {
        let layers = [2usize, 3, 5, 6];
        assert_eq!(layer_name(&layers, 0, 1, 0), "layer 2");
        assert_eq!(layer_name(&layers, 0, 1, 3), "layer 6");
        let shared = [0usize, 1];
        assert_eq!(layer_name(&shared, 1, 2, 0), "the MTP block's layer");
        assert_eq!(layer_name(&shared, 1, 2, 1), "layer 0");
        assert_eq!(layer_name(&shared, 1, 2, 4), "layer 1");
    }

    #[test]
    fn the_line_of_a_tier_without_staging_says_where_it_ends() {
        let line = ends_at_the_cap_line(1 << 30, 5 << 30);
        assert!(line.contains("1.00 GiB") && line.contains("5.00 GiB"), "{line}");
        assert!(line.contains("no ordinary RAM"), "{line}");
        assert!(line.contains("after the plan"), "{line}");
    }

    /// The tier says for whom it gave way, where that is the prompt cache: a conversation that
    /// holds nothing the tier could have had is not named.
    #[test]
    fn the_line_of_a_shrink_names_the_conversations_that_hold_the_room() {
        let shrink = RamShrink {
            pieces: 1,
            bytes: 1 << 26,
            held: 1 << 30,
            target: 1 << 30,
            at_floor: false,
            visible: false,
            goes_on: false,
        };
        let kept = |far| ares_runtime::Kept {
            conversations: 3,
            cells: 30_000,
            far,
            ..ares_runtime::Kept::default()
        };
        assert!(!shrink_line(&shrink, kept(0)).contains("conversation"));
        let line = shrink_line(&shrink, kept(1 << 29));
        assert!(line.contains("3 conversation(s)") && line.contains("512.0 MiB"), "{line}");
    }

    /// A shrink to what else the engine keeps in the memory the devices reach says that the tier's
    /// place in ordinary RAM is taken next only where the tier may go on there.
    #[test]
    fn the_line_of_a_shrink_says_whether_the_tier_goes_on_in_ordinary_ram() {
        let shrink = |goes_on| RamShrink {
            pieces: 1,
            bytes: 1 << 26,
            held: 1 << 30,
            target: 1 << 30,
            at_floor: false,
            visible: true,
            goes_on,
        };
        let kept = ares_runtime::Kept::default();
        assert!(shrink_line(&shrink(true), kept).contains("ordinary RAM"));
        assert!(!shrink_line(&shrink(false), kept).contains("ordinary RAM"));
    }
}
