//! Which of their kernels the experts' decode steps run on a device, measured when a model is
//! loaded ([`ExpertKernels::measure`]).
//!
//! Two choices depend on the card, not on the shape alone (measured 2026-11-29,
//! `docs/dev/experiments/kernel-profile.md`, "Lever 1, the rest"):
//!
//! - Gate and up of the plain form have two shapes that give the same bits: 8 warps a block of
//!   32 values, each 4 one after the other, or 4 warps of 8, two at a time. A step of few rows
//!   is a grid of a block per 32 values of each expert, a wave or two of blocks on these cards,
//!   and which shape fills the card's multiprocessors better depends on how many it has and
//!   how many blocks it holds at once; with many rows the first shape is never slower.
//! - Down of the types of blocks of 32 values in the UD files (Q5_1, Q8_0) has the template's
//!   kernel and the kernel in rows (a warp takes 4 output rows whole), which give the same
//!   bits (#147: until 2026-12-03 they summed in another order, one of them ran for every
//!   number of rows, and two loads of a file on the RTX 4060 Ti chose differently from a 4-row
//!   time that came out 510 or 521 us, so the replies of two loads differed).
//!
//! The probe times each on the model's own experts ([`ExpertSample`]: how fast IQ2_S decodes
//! depends on which rows of its codebook the weights name, and random bytes measured the second
//! shape slower than the first at 4 rows where a real layer has it 6 % faster; random bytes only
//! where no sample is given), in turn, for steps of 1, 2, 4 and 8 rows whose rows pick experts
//! as a model's do (a row shares a fifth of its experts with the next: 10, 18, 34 and 66
//! experts of a step for a top 10, each in a slot of its own; no layer of a burst reads the
//! experts of the layer before, and no burst finds the one before in the L2 cache, as a model's
//! layers, whose experts are their own), and keeps the faster; a kernel within [`AS_FAST_WITHIN`] of the
//! other is not taken for it. Down is timed after gate and up, as a model's layer runs it (timed
//! alone, a burst's down kernels find much of the step's down matrices in the L2 cache, which a
//! model's gate and up read over in between: the kernel in rows then measured 3 to 10 % faster
//! at 8 rows than in a layer, on the RTX 4070 and the RTX 4060 Ti), and the kernel in rows is
//! taken for a number of rows where the layer is faster with it by the margin. These speeds
//! are of the kernel in rows before #147, which summed in another order: on the RTX 4060 Ti
//! the bench measured it 2 to 5 % faster at 1 and 2 rows of the UD files' types and 0.4 to
//! 0.6 % slower at 8. The kernel of now keeps a partial sum per expert of a group (`R * NB`
//! more registers a lane) and is not measured there yet; the probe takes it only where it
//! measures it faster. The probe times both down kernels at every number of rows (before, it
//! stopped at the first number of rows where the kernel in rows was slower).
//!
//! Every choice is a matter of speed only: the kernels of a choice give the bits the first
//! kernels give, so two loads that measure differently still give the same replies.

use std::sync::Mutex;

use super::{EXPERT_ROWS, ExpertChoice, ExpertKernels, ExpertShape, HEADER_BYTES, Launch};
use crate::error::{Result, invalid};
use crate::kernels::types;
use crate::memory::DeviceBuffer;
use crate::stream::{Event, Stream};

/// The other kernel is taken only when it is faster than this factor of the first: the
/// probe's noise is about a percent.
const AS_FAST_WITHIN: f32 = 0.98;

/// For how many of the numbers of rows of [`EXPERT_ROWS`] (1, 2 and 4) gate and up may take
/// the second shape. At 8 rows its kernel (115 registers) ran 4 % faster than the first on the
/// RTX 4060 Ti over 192 MB of slots and 8 % slower over 384 MB (`expert_layer_bench`, IQ2_S),
/// while the first ran the same over both: it depends on how much memory the slots span, which
/// the probe's 100 to 300 MB cannot show for a model's gigabytes of slots.
const SHAPED_ROWS: usize = 3;

/// The bytes of one of a model's experts, as a slot holds them: the probe of
/// [`ExpertKernels::measure`] times the kernels on such experts.
#[derive(Clone, Copy, Debug)]
pub struct ExpertSample<'a> {
    /// Gate, up and down, each the bytes of one expert's matrix in the shape's types.
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
}

/// Every choice measured in this process, with the ordinal of its device: the kernels of a
/// device loaded again (a part opened for a trial of its placement, then for good, or a model
/// loaded again) take the first measurement instead of probing once more.
static MEASURED: Mutex<Vec<(u32, ExpertShape, ExpertChoice)>> = Mutex::new(Vec::new());

impl ExpertKernels {
    /// Makes every later [`ExpertKernels::measure`] of `shape` on the device `ordinal` in this
    /// process take `choice` without probing, as if it had measured it: for a test or a bench
    /// that runs a model on kernels the probe may choose on another card.
    pub fn assume(ordinal: u32, shape: &ExpertShape, choice: ExpertChoice) {
        let mut measured = MEASURED.lock().unwrap_or_else(|e| e.into_inner());
        measured.retain(|(device, s, _)| !(*device == ordinal && s == shape));
        measured.push((ordinal, *shape, ExpertChoice { measured: true, ..choice }));
    }

    /// Measures which kernels run the layers of `shape` on this device and keeps the choice for
    /// [`ExpertKernels::experts`]; returns it, and the same without measuring again if it has
    /// been measured on the device in this process. A loader calls it once per expert shape of
    /// its model, before the expert slots are filled and while the device is idle (a kernel of
    /// another context that runs at the same time is measured into the choice).
    ///
    /// `samples` are some of the model's experts of the shape (8 are plenty; none: random
    /// bytes). A shape whose types have one kernel each is not probed. Otherwise the probe takes as many
    /// slots of the shape as a step of 8 rows picks experts (66 for a top 10; more on a card
    /// whose L2 cache holds a third of them) and a few MiB beside them, freed on return: 100
    /// MiB for Flash-Next's IQ2_XS file, 200 to 290 MiB for its UD files; fewer slots when that
    /// much is not free. It took 140 to 240 ms a shape of the UD files' types on the local
    /// cards (random bytes, 2026-12-04), up to 75 ms more than before #147, when it stopped
    /// timing down in rows at the first number of rows where that was slower.
    pub fn measure(
        &self,
        shape: &ExpertShape,
        samples: &[ExpertSample<'_>],
    ) -> Result<ExpertChoice> {
        let known = self.choice(shape);
        if known.measured {
            return Ok(known);
        }
        let ordinal = self.device.ordinal();
        let earlier = MEASURED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(device, s, _)| *device == ordinal && s == shape)
            .map(|(_, _, choice)| *choice);
        if let Some(choice) = earlier {
            self.keep_choice(shape, choice);
            return Ok(choice);
        }
        shape.check()?;
        let has = |table: &[Option<[crate::module::Function; 4]>], ty| {
            types::index(ty).is_some_and(|i| table[i].is_some())
        };
        let shaped = has(&self.gate_up_w4, shape.gate_ty);
        let in_rows = has(&self.down_rows, shape.down_ty) && !Self::fields(shape);
        let mut choice = ExpertChoice { measured: true, ..ExpertChoice::DEFAULT };
        if shaped || in_rows {
            let (gate_up_us, down_us) = self.probe(shape, samples, shaped, in_rows)?;
            choice.gate_up_us = gate_up_us;
            choice.down_us = down_us;
            for (rows, us) in gate_up_us.iter().enumerate().take(SHAPED_ROWS) {
                choice.gate_up_w4[rows] = shaped && us[1] < us[0] * AS_FAST_WITHIN;
            }
            for (rows, us) in down_us.iter().enumerate() {
                choice.down_rows[rows] = in_rows && us[1] > 0.0 && us[1] < us[0] * AS_FAST_WITHIN;
            }
        }
        MEASURED.lock().unwrap_or_else(|e| e.into_inner()).push((ordinal, *shape, choice));
        self.keep_choice(shape, choice);
        Ok(choice)
    }

    /// The time of each kernel the probe compares, microseconds a layer, for 1, 2, 4 and 8
    /// rows: `[gate and up in the first shape, in the second]` and the layer's experts whole
    /// `[with down by the template, in rows]`, 0 for what is not compared.
    #[allow(clippy::type_complexity)]
    fn probe(
        &self,
        shape: &ExpertShape,
        samples: &[ExpertSample<'_>],
        shaped: bool,
        in_rows: bool,
    ) -> Result<([[f32; 2]; 4], [[f32; 2]; 4])> {
        /// Every kernel is timed this many times, in turn with the other, as a run of `BURST`
        /// layers; its fastest run counts. The first round warms the clocks and the caches up
        /// and is not counted.
        const ROUNDS: usize = 3;
        const BURST: u32 = 12;
        /// The bytes of random data the weights are made of without samples, repeated.
        const PATTERN: usize = 1 << 20;
        let device = &self.device;
        let k = shape.top_k;
        let slot = shape.slot_bytes().unwrap_or(u64::MAX);
        let max_rows = *EXPERT_ROWS.last().unwrap_or(&1);
        // A slot for every expert a step of the most rows picks, and at least three times the
        // L2 cache, so that the experts of a step and of consecutive layers come from memory;
        // fewer (down to 2 top_k) when that much memory is not free.
        let l2 = u64::from(device.info().l2_cache_bytes);
        let wanted = (u64::from(picked_by(k, max_rows)).max((3 * l2).div_ceil(slot)) as u32)
            .min(shape.n_experts);
        let mut n_slots = wanted;
        let pool = loop {
            match DeviceBuffer::new(device, u64::from(n_slots) * slot) {
                Ok(pool) => break pool,
                Err(e) if n_slots <= 2 * k => return Err(e),
                Err(_) => n_slots = (n_slots / 2).max(2 * k).min(shape.n_experts),
            }
        };
        let stream = Stream::new(device, 0)?;
        // The samples in the first slots, then copied into the others; or random bytes.
        let mut filled = if samples.is_empty() {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let pattern: Vec<u8> = (0..PATTERN.min(pool.len() as usize))
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 32) as u8
                })
                .collect();
            pool.write(0, &pattern)?;
            pattern.len() as u64
        } else {
            let parts = [
                (0, shape.pair_bytes()),
                (shape.up_offset().unwrap_or(0), shape.pair_bytes()),
                (shape.down_offset().unwrap_or(0), shape.down_bytes()),
            ];
            let n = samples.len().min(n_slots as usize);
            for (i, sample) in samples[..n].iter().enumerate() {
                let data = [sample.gate, sample.up, sample.down];
                for ((offset, bytes), data) in parts.iter().zip(data) {
                    if *bytes != Some(data.len() as u64) {
                        return Err(invalid(
                            "expert sample",
                            format!("{} bytes where the shape has {bytes:?}", data.len()),
                        ));
                    }
                    pool.write(i as u64 * slot + offset, data)?;
                }
            }
            n as u64 * slot
        };
        while filled < pool.len() {
            let len = filled.min(pool.len() - filled);
            // SAFETY: both ranges are inside `pool` and do not overlap.
            unsafe { stream.copy(pool.ptr().offset(filled), pool.ptr(), len as usize)? };
            filled += len;
        }
        // Expert e is in slot e m mod n_slots, m prime to n_slots: the experts of a group of
        // rows are scattered over the slots, as a model's are.
        let m = [37u32, 41, 43, 47].into_iter().find(|m| !n_slots.is_multiple_of(*m)).unwrap_or(1);
        let table: Vec<u8> = (0..shape.n_experts)
            .flat_map(|e| if e < n_slots { (e * m % n_slots) as i32 } else { -1 }.to_le_bytes())
            .collect();
        let table_buffer = DeviceBuffer::new(device, table.len() as u64)?;
        table_buffer.write(0, &table)?;
        let record_stride = shape.record_bytes(max_rows).next_multiple_of(16);
        let records = DeviceBuffer::new(device, u64::from(BURST) * record_stride)?;
        let act = DeviceBuffer::new(
            device,
            crate::Kernels::quantized_activation_bytes(shape.n_embd, max_rows),
        )?;
        let hidden = DeviceBuffer::new(device, shape.hidden_bytes(max_rows))?;
        let out = DeviceBuffer::new(device, 4 * u64::from(max_rows) * u64::from(shape.n_embd))?;
        // The rows' codes random, their scales and the hidden values of the byte 0x3c (finite
        // numbers in every form).
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let codes = (crate::Kernels::quantized_activation_bytes(shape.n_embd, max_rows) as usize)
            .min(max_rows as usize * shape.n_embd as usize);
        let mut bytes = vec![0x3cu8; act.len() as usize];
        for b in &mut bytes[..codes] {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = (state >> 32) as u8;
        }
        act.write(0, &bytes)?;
        // SAFETY: the whole of each buffer.
        unsafe {
            stream.fill(hidden.ptr(), 0x3c, hidden.len() as usize)?;
            stream.fill(out.ptr(), 0, out.len() as usize)?;
        }
        stream.synchronize()?;
        // Written before every timed run, so that it finds nothing of the run before in the
        // L2 cache (the runs of the two kernels take turns over the same slots).
        let flush = DeviceBuffer::new(device, 2 * l2.max(1 << 20))?;
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        let mut gate_up_us = [[0.0f32; 2]; 4];
        let mut down_us = [[0.0f32; 2]; 4];
        for (index, &n_rows) in EXPERT_ROWS.iter().enumerate().rev() {
            // Each layer of a burst starts after the experts of the layer before
            // ([`probe_record`]), so that it reads none of them from the L2 cache.
            for layer in 0..BURST {
                let first = layer * picked_by(k, n_rows);
                let record = probe_record(shape, n_rows, first, n_slots);
                records.write(u64::from(layer) * record_stride, &record)?;
            }
            let groups = Some(shape.top_k * n_rows);
            let time = |choice: &ExpertChoice, launch: Launch| -> Result<f32> {
                // SAFETY: the whole of the buffer.
                unsafe { stream.fill(flush.ptr(), 0, flush.len() as usize)? };
                start.record(&stream)?;
                for layer in 0..BURST {
                    let record = records.ptr().offset(u64::from(layer) * record_stride);
                    // SAFETY: the buffers were sized for this shape and up to 8 rows; every
                    // expert a record names is in its slot.
                    unsafe {
                        self.experts_with(
                            &stream,
                            shape,
                            pool.ptr(),
                            table_buffer.ptr().into(),
                            None,
                            record,
                            act.ptr(),
                            hidden.ptr(),
                            out.ptr(),
                            None,
                            n_rows,
                            groups,
                            choice,
                            launch,
                        )?
                    };
                }
                end.record(&stream)?;
                end.synchronize()?;
                Ok(end.elapsed_ms_since(&start)? * 1000.0 / BURST as f32)
            };
            // A round times gate and up in the first shape and, where it is measured, the
            // other; then the whole layer (gate and up in the first shape, module docs) with
            // each way of the down product. The first round warms up
            // (`ares_core::timing::fastest`, the loop of every measurement at load).
            let gate_runs = [false, true]
                .into_iter()
                .filter(|&other| !other || (shaped && index < SHAPED_ROWS))
                .map(|other| (Launch::GateUp, other));
            let down_runs =
                [false, true].into_iter().filter(|_| in_rows).map(|other| (Launch::Both, other));
            let runs: Vec<(Launch, bool)> = gate_runs.chain(down_runs).collect();
            let times = ares_core::timing::fastest(runs.len(), 1, ROUNDS, |run| {
                let (launch, other) = runs[run];
                let choice = match launch {
                    Launch::GateUp => {
                        ExpertChoice { gate_up_w4: [other; 4], ..ExpertChoice::DEFAULT }
                    }
                    _ => ExpertChoice { down_rows: [other; 4], ..ExpertChoice::DEFAULT },
                };
                time(&choice, launch)
            })?;
            let mut gate_best = [f32::INFINITY; 2];
            let mut down_best = [f32::INFINITY; 2];
            for (&(launch, other), us) in runs.iter().zip(times) {
                let best = if launch == Launch::GateUp { &mut gate_best } else { &mut down_best };
                best[usize::from(other)] = us;
            }
            let finite = |us: f32| if us.is_finite() { us } else { 0.0 };
            gate_up_us[index] = gate_best.map(finite);
            down_us[index] = down_best.map(finite);
        }
        Ok((gate_up_us, down_us))
    }
}

/// What an expert costs a decode step on a device when the kernels read it where it lies in
/// page-locked RAM, against an upload of it into a slot ([`ExpertKernels::price_in_ram`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InRamPrice {
    /// Seconds a layer's experts of one row take more with one of them read in RAM than with
    /// all of them in slots.
    pub in_place: f64,
    /// Seconds one expert takes to upload from page-locked RAM into a slot.
    pub upload: f64,
    /// Seconds a layer's experts of one row take more with one of them uploaded once the host
    /// has seen its router's point of the step (an event it polls), as the store serves a miss
    /// over the link: the upload and the host's reaction to the step.
    pub served: f64,
    /// The bytes of an expert.
    pub expert_bytes: u64,
}

/// The experts [`ExpertKernels::price_in_ram`] reads in RAM: enough of them that no launch
/// finds the one before in the L2 cache.
fn in_ram_experts(shape: &ExpertShape, stride: u64) -> u32 {
    let in_ram = ((64u64 << 20) / stride.max(1)).clamp(8, 64) as u32;
    in_ram.min(shape.n_experts.saturating_sub(shape.top_k)).max(1)
}

impl ExpertKernels {
    /// The page-locked bytes [`ExpertKernels::price_in_ram`] takes for a moment for experts of
    /// `shape`, up to 64 MiB: for the caller to book under its limit of page-locked memory.
    pub fn price_in_ram_bytes(shape: &ExpertShape) -> u64 {
        shape.slot_bytes().map_or(0, |stride| u64::from(in_ram_experts(shape, stride)) * stride)
    }

    /// Measures [`InRamPrice`] on this device for experts of `shape` (#219): the layer's
    /// experts of one row, all in slots and with one of them read where it lies in page-locked
    /// RAM mapped for the device, a different one each launch (from 32 to 64 MiB of them, beyond
    /// the L2 cache), in turn; and uploads of the same experts. The fastest of three rounds
    /// counts: other work on the machine makes a round slower, never faster. And the layer with
    /// that expert served as the store serves a miss over the link: the host, which polls an
    /// event the step records, uploads it and writes its entry. The kernels are launched before
    /// that and wait for its slot; with `split` they are launched behind those copies, as in a
    /// step that is split at its experts. AMD's kernels do not wait (`ARES_EXPERT_MAX_POLLS`):
    /// they are priced with `split`, or they would end at once without the expert, which is no
    /// price of anything. What it takes, for a moment: `top_k + 1` slots and a few KiB of
    /// VRAM, [`ExpertKernels::price_in_ram_bytes`] of page-locked RAM. Nothing stays.
    pub fn price_in_ram(&self, shape: &ExpertShape, split: bool) -> Result<InRamPrice> {
        const ROUNDS: usize = 3;
        const BURST: u32 = 16;
        shape.check()?;
        let device = &self.device;
        let k = shape.top_k;
        let stride =
            shape.slot_bytes().ok_or_else(|| invalid("expert shape", "sizes overflow".into()))?;
        if shape.n_experts < k + 1 {
            return Err(invalid("expert shape", "too few experts to price one in RAM".into()));
        }
        let in_ram = in_ram_experts(shape, stride);
        let stream = Stream::new(device, 0)?;
        // Slot k takes the expert uploaded for the step.
        let pool = DeviceBuffer::new(device, u64::from(k + 1) * stride)?;
        let (mut host, at) =
            crate::memory::PinnedBuffer::mapped(device, (u64::from(in_ram) * stride) as usize)?;
        // Weights that decode to ordinary values in every type: the same byte everywhere.
        // SAFETY: the whole of each buffer.
        unsafe {
            std::ptr::write_bytes(host.as_mut_ptr(), 0x11, (u64::from(in_ram) * stride) as usize);
            stream.fill(pool.ptr(), 0x11, (u64::from(k) * stride) as usize)?;
        }
        let n_experts = shape.n_experts;
        let table: Vec<u8> =
            (0..n_experts).flat_map(|e| if e < k { e as i32 } else { -1 }.to_le_bytes()).collect();
        let slot_table = DeviceBuffer::new(device, table.len() as u64)?;
        slot_table.write(0, &table)?;
        let mut far = vec![0u8; (u64::from(n_experts) * super::FarExpert::BYTES) as usize];
        let (up, down) = (shape.up_offset().unwrap_or(0), shape.down_offset().unwrap_or(0));
        for i in 0..in_ram {
            let base = at.offset(u64::from(i) * stride).as_raw();
            let record = super::FarExpert { gate: base, up: base + up, down: base + down };
            let e = (k + i) as usize;
            far[e * 32..e * 32 + 32].copy_from_slice(&record.to_bytes());
        }
        let far_table = DeviceBuffer::new(device, far.len() as u64)?;
        far_table.write(0, &far)?;
        // Record 0: the row's experts all in slots; record 1 + i: the last of them is expert
        // k + i, in RAM.
        let record_bytes = shape.record_bytes(1);
        let records = DeviceBuffer::new(device, record_bytes * u64::from(1 + in_ram))?;
        for r in 0..=in_ram {
            let mut experts: Vec<u32> = (0..k).collect();
            if r > 0 {
                experts[k as usize - 1] = k + r - 1;
            }
            let mut record = one_row_record(&experts);
            record.resize(record_bytes as usize, 0);
            records.write(u64::from(r) * record_bytes, &record)?;
        }
        let act =
            DeviceBuffer::new(device, crate::Kernels::quantized_activation_bytes(shape.n_embd, 1))?;
        let hidden = DeviceBuffer::new(device, shape.hidden_bytes(1))?;
        let out = DeviceBuffer::new(device, u64::from(shape.n_embd) * 4)?;
        // SAFETY: the whole of each buffer.
        unsafe {
            stream.fill(act.ptr(), 0, act.len() as usize)?;
            stream.fill(out.ptr(), 0, out.len() as usize)?;
        }
        let (start, end) = (Event::timed(device)?, Event::timed(device)?);
        let mut next = 0u32;
        let mut time = |in_ram_launch: bool| -> Result<f64> {
            start.record(&stream)?;
            for _ in 0..BURST {
                let r = if in_ram_launch {
                    next = next % in_ram + 1;
                    next
                } else {
                    0
                };
                // SAFETY: the buffers are sized for this shape and one row; every expert a
                // record names is in its slot or published in RAM.
                unsafe {
                    self.experts(
                        &stream,
                        shape,
                        pool.ptr(),
                        slot_table.ptr(),
                        Some(far_table.ptr()),
                        records.ptr().offset(u64::from(r) * record_bytes),
                        act.ptr(),
                        hidden.ptr(),
                        out.ptr(),
                        None,
                        1,
                        Some(k),
                    )?
                };
            }
            end.record(&stream)?;
            end.synchronize()?;
            Ok(f64::from(end.elapsed_ms_since(&start)?) / 1e3 / f64::from(BURST))
        };
        let (mut slots, mut read) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..ROUNDS {
            slots = slots.min(time(false)?);
            read = read.min(time(true)?);
        }
        let mut upload = f64::INFINITY;
        for _ in 0..ROUNDS {
            start.record(&stream)?;
            for i in 0..BURST {
                let from = (u64::from(i % in_ram) * stride) as usize;
                // SAFETY: inside both buffers; the copies have run when `end` has.
                unsafe {
                    stream.copy_from_host(pool.ptr(), host.as_ptr().add(from), stride as usize)?
                };
            }
            end.record(&stream)?;
            end.synchronize()?;
            upload = upload.min(f64::from(end.elapsed_ms_since(&start)?) / 1e3 / f64::from(BURST));
        }
        // Served over the link: record 1 names expert k without a record in RAM and without an
        // entry; the host uploads it into slot k once it sees the step's event, as the store
        // does once a route record arrives.
        far_table.write(u64::from(k) * super::FarExpert::BYTES, &[0u8; 32])?;
        let side = Stream::new(device, 0)?;
        let routed = Event::new(device)?;
        let mut entry = crate::memory::PinnedBuffer::new(device, 8)?;
        // SAFETY: the pinned word is written before any copy reads it, and lives until the
        // copies have run.
        unsafe {
            std::ptr::copy_nonoverlapping((k as i32).to_le_bytes().as_ptr(), entry.as_mut_ptr(), 4)
        };
        // The layer whose record names expert k, launched before the expert is there or behind
        // its upload.
        let missing = || {
            // SAFETY: as for the launches above; the expert gets its slot before the kernels
            // read it.
            unsafe {
                self.experts(
                    &stream,
                    shape,
                    pool.ptr(),
                    slot_table.ptr(),
                    Some(far_table.ptr()),
                    records.ptr().offset(record_bytes),
                    act.ptr(),
                    hidden.ptr(),
                    out.ptr(),
                    None,
                    1,
                    Some(k),
                )
            }
        };
        let handed = Event::new(device)?;
        let mut served = f64::INFINITY;
        for _ in 0..ROUNDS {
            let mut total = 0.0;
            for i in 0..BURST {
                slot_table.write(4 * u64::from(k), &(-1i32).to_le_bytes())?;
                start.record(&stream)?;
                routed.record(&stream)?;
                if !split {
                    missing()?;
                    end.record(&stream)?;
                }
                while !routed.is_done()? {
                    std::hint::spin_loop();
                }
                let from = (u64::from(i % in_ram) * stride) as usize;
                // SAFETY: inside the pool's spare slot and the pinned buffers, which outlive
                // the copies (`end` and `side` are waited for below).
                unsafe {
                    side.copy_from_host(
                        pool.ptr().offset(u64::from(k) * stride),
                        host.as_ptr().add(from),
                        stride as usize,
                    )?;
                    side.copy_from_host(
                        slot_table.ptr().offset(4 * u64::from(k)),
                        entry.as_ptr(),
                        4,
                    )?;
                }
                if split {
                    handed.record(&side)?;
                    stream.wait_event(&handed)?;
                    missing()?;
                    end.record(&stream)?;
                }
                end.synchronize()?;
                side.synchronize()?;
                total += f64::from(end.elapsed_ms_since(&start)?) / 1e3;
            }
            served = served.min(total / f64::from(BURST));
        }
        Ok(InRamPrice {
            in_place: (read - slots).max(0.0),
            upload,
            served: (served - slots).max(0.0),
            expert_bytes: stride,
        })
    }
}

/// A route record of one row that picks `experts`, each with weight 0.1, in the order the
/// router writes groups (ascending).
fn one_row_record(experts: &[u32]) -> Vec<u8> {
    let mut sorted = experts.to_vec();
    sorted.sort_unstable();
    let k = sorted.len();
    let mut record = vec![0u8; HEADER_BYTES + k * 8];
    for (at, word) in [1u32, k as u32, 0, k as u32].iter().enumerate() {
        record[4 * at..4 * at + 4].copy_from_slice(&word.to_le_bytes());
    }
    for (first_pair, expert) in sorted.iter().enumerate() {
        record.extend_from_slice(&expert.to_le_bytes());
        record.extend_from_slice(&(-1i32).to_le_bytes());
        record.extend_from_slice(&1u32.to_le_bytes());
        record.extend_from_slice(&(first_pair as u32).to_le_bytes());
        for b in 0..crate::kernels::MAX_BATCH {
            let weight = if b == 0 { 0.1f32 } else { 0.0 };
            record.extend_from_slice(&weight.to_le_bytes());
        }
    }
    record
}

/// The experts of the slots each row of a probe step picks after the first: a row shares a
/// fifth of its `k` experts with the row before (rows of a model's step pick 64 to 74
/// experts of 80 at a top 10 of 512).
fn row_step(k: u32) -> u32 {
    (k - k / 5).max(1)
}

/// How many experts a probe step of `n_rows` rows picks.
fn picked_by(k: u32, n_rows: u32) -> u32 {
    (n_rows - 1) * row_step(k) + k
}

/// The route record of a probe step of `n_rows` rows whose first row picks the experts `first`
/// to `first + k - 1` of the slots, and row b those from `first + b` [`row_step`] on (module
/// docs): its header, the picks (unused by the decode kernels) and the groups, as
/// `ares_expert_select` writes them.
fn probe_record(shape: &ExpertShape, n_rows: u32, first: u32, n_slots: u32) -> Vec<u8> {
    let k = shape.top_k;
    let mut rows_of = std::collections::BTreeMap::<u32, u32>::new();
    for b in 0..n_rows {
        for j in 0..k {
            let expert = (first + b * row_step(k) + j) % n_slots;
            *rows_of.entry(expert).or_insert(0) |= 1 << b;
        }
    }
    let cap = (k * n_rows) as usize;
    let mut record = vec![0u8; HEADER_BYTES + cap * 8];
    // The header: token, groups, missing experts, pairs.
    let header = [1u32, rows_of.len() as u32, 0, cap as u32];
    for (at, word) in header.iter().enumerate() {
        record[4 * at..4 * at + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut first_pair = 0u32;
    for (expert, rows) in rows_of {
        let mut group = Vec::with_capacity(super::GROUP_BYTES);
        group.extend_from_slice(&expert.to_le_bytes());
        group.extend_from_slice(&(expert as i32).to_le_bytes());
        group.extend_from_slice(&rows.to_le_bytes());
        group.extend_from_slice(&first_pair.to_le_bytes());
        for b in 0..crate::kernels::MAX_BATCH {
            let weight = if rows >> b & 1 == 1 { 0.1f32 } else { 0.0 };
            group.extend_from_slice(&weight.to_le_bytes());
        }
        record.extend_from_slice(&group);
        first_pair += rows.count_ones();
    }
    record
}
