//! Mistral 5 Nano's pixtral tower on one device: an image's patch rows in, the adapter's rows
//! of the language model's width out (cell rows with the `[IMG_BREAK]` rows between lines), in
//! a buffer on the device.
//!
//! The pass is the reference's ([`crate::nemochonk::vision::reference`]) on the kernels of
//! either backend, through `ares-gpu` as the other towers ([`crate::qwen3vl::DeviceTower`],
//! [`crate::muse_glimmer::vision::DeviceTower`]), with its homes of the weights (`crate::vision::placed`)
//! and its groups of [`GROUP_PATCHES`] patches for a block's row-by-row work.
//!
//! - the stem has only the patch product (`v.pre_ln` is an RMS norm in place, f32);
//! - a block's norms are RMS norms without bias: `ln1` and `ln2` write the next products'
//!   f16 activations (`TowerKernels::rms_norm_f16`);
//! - query, key and value are three products into three f32 planes, rotated in this
//!   projector's order and written as f16 rows per head (`TowerKernels::rotate_2d`);
//! - attention is the whole image at `head_dim` values a head (`TowerKernels::attention`);
//! - the MLP's gate and up products are two f32 planes and `silu(gate) * up` writes the next
//!   product's f16 input (`TowerKernels::gate_f16`); the residuals are `Kernels::add_to_f32`
//!   (no bias);
//! - the merger's input norm, the optional `post_ln` and the required `mm.input_norm` are
//!   `Kernels::rms_norm_f32` in place; the 2x2 merge is `TowerKernels::gather` into four patch
//!   rows side by side, and the merger's columns were put in that order when its unit was
//!   written;
//! - the adapter's two matrices use `TowerKernels::gelu_f16` (tanh GELU) with a zero bias
//!   vector from the unit, and the last unit puts `v.token_embd.img_break` at row `cells`,
//!   then `TowerKernels::gather` maps every output row (cell or break) to its source row.

use ares_core::GgmlType;
use ares_gpu::DeviceBuffer as _;
use ares_gpu::{
    Device as _, DevicePtr, Gpu, HeadShape, Kernels as _, PrefillPath, Stream as _,
    TowerKernels as _, WeightRange,
};

use crate::files::Matrix;
use crate::nemochonk::vision::config::Config;
use crate::nemochonk::vision::image::{Order, Row, patch_rows};
use crate::nemochonk::vision::plan::{
    MatrixTypes, Plan, ScratchPlan, Unit, UnitKind, merger_device_type,
};
use crate::nemochonk::vision::reference::Rows;
use crate::nemochonk::vision::weights::Weights;
use crate::qwen3vl::Home;
use crate::qwen3vl::device::plan::{GROUP_PATCHES, Layout, MatrixAt};
use crate::qwen3vl::error::{Error, Result};
use crate::vision::placed::Placed;

/// The activations of one image, on the device, for images of up to [`ScratchPlan::max_cells`]
/// cells and [`ScratchPlan::max_prompt_rows`] output rows.
#[derive(Debug)]
pub struct Scratch<B: Gpu> {
    buffer: B::DeviceBuffer,
    plan: ScratchPlan,
}

/// What the host writes into a scratch before a pass: the patch rows (padded to the patch
/// matrix's inputs), the place of every patch, the gather into the merged rows and the output
/// row map (a cell's index or the break row's).
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    pub rows: Vec<u8>,
    pub places: Vec<u8>,
    pub gather: Vec<u8>,
    pub row_index: Vec<u8>,
}

impl Inputs {
    /// The inputs of patch rows of `n` values in `order`, padded to `n_in` values a row.
    pub fn new(rows: &[f32], n: usize, n_in: usize, order: &Order) -> Self {
        let mut padded = Vec::with_capacity(order.n_patches() * n_in * 4);
        for row in rows.chunks_exact(n) {
            padded.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            padded.resize(padded.len() + (n_in - n) * 4, 0);
        }
        let cells = order.cells() as u32;
        let row_index: Vec<u8> = order
            .rows()
            .into_iter()
            .flat_map(|row| {
                let at = match row {
                    Row::Cell(cell) => cell as u32,
                    Row::Break => cells,
                };
                at.to_le_bytes()
            })
            .collect();
        Self {
            rows: padded,
            places: order
                .places
                .iter()
                .flat_map(|&(x, y)| [x.to_le_bytes(), y.to_le_bytes()])
                .flatten()
                .collect(),
            gather: order.gather.iter().flat_map(|i| i.to_le_bytes()).collect(),
            row_index,
        }
    }
}

impl<B: Gpu> Scratch<B> {
    /// The largest image, in merged cells.
    pub fn max_cells(&self) -> u32 {
        self.plan.max_cells
    }

    /// The most output rows, break rows included.
    pub fn max_prompt_rows(&self) -> u32 {
        self.plan.max_prompt_rows
    }

    /// Its bytes on the device.
    pub fn bytes(&self) -> u64 {
        self.buffer.len()
    }

    /// Writes an image's inputs, waited for.
    pub fn write_inputs(&self, inputs: &Inputs) -> Result<()> {
        let p = &self.plan;
        let fits = inputs.rows.len() as u64 <= p.attended.end - p.attended.start
            && inputs.places.len() as u64 <= p.places.end - p.places.start
            && inputs.gather.len() as u64 <= p.gather.end - p.gather.start
            && inputs.row_index.len() as u64 <= p.row_index.end - p.row_index.start;
        if !fits {
            return Err(Error::Device {
                what: "an image".to_owned(),
                problem: "its inputs do not fit the scratch".to_owned(),
            });
        }
        self.buffer.write(p.attended.start, &inputs.rows)?;
        self.buffer.write(p.places.start, &inputs.places)?;
        self.buffer.write(p.gather.start, &inputs.gather)?;
        self.buffer.write(p.row_index.start, &inputs.row_index)?;
        Ok(())
    }

    /// Where a pass may write its rows when its caller has no buffer of its own for them:
    /// over the attention's output, which the last unit no longer reads.
    pub fn output(&self) -> DevicePtr {
        self.at(&self.plan.attended)
    }

    /// The byte offset of [`Scratch::output`] in the buffer.
    pub fn output_offset(&self) -> u64 {
        self.plan.attended.start
    }

    /// The buffer itself.
    pub fn buffer(&self) -> &B::DeviceBuffer {
        &self.buffer
    }

    fn at(&self, range: &std::ops::Range<u64>) -> DevicePtr {
        self.buffer.ptr().offset(range.start)
    }
}

/// The geometry of one pass.
struct Pass<'a, B: Gpu> {
    scratch: &'a Scratch<B>,
    patches: u32,
    cells: u32,
    rows: u32,
    out: DevicePtr,
}

/// The tower of one projector on one device.
pub struct DeviceTower<B: Gpu> {
    device: B::Device,
    config: Config,
    kernels: B::Kernels,
    tower: B::TowerKernels,
    plan: Plan,
    layout: Layout,
    placed: Placed<B>,
    /// `rope_base^(-2 / (head_dim / 2))` as the reference builds it.
    step: f32,
    /// `rope_base^(-2 / head_dim)`.
    odd: f32,
    /// What the attention's scores are multiplied by.
    scale: f32,
}

impl<B: Gpu> std::fmt::Debug for DeviceTower<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceTower")
            .field("device", &self.device)
            .field("home", &self.home())
            .field("image_bytes", &self.plan.image_bytes())
            .finish()
    }
}

/// The groups of a block's row-by-row work: (first patch, patches).
fn groups(patches: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..patches)
        .step_by(GROUP_PATCHES as usize)
        .map(move |p0| (p0, GROUP_PATCHES.min(patches - p0)))
}

impl<B: Gpu> DeviceTower<B> {
    /// Lays the weights of a projector out on `device` in `home`. Refused for a kernel that is
    /// not written yet (naming it), a matrix whose type has no tile kernel, whose weights are
    /// beyond the range of f16, a head size the attention has no kernel for, or a width whose
    /// activations the pass cannot pad.
    pub fn load(
        device: &B::Device,
        kernels: &B::Kernels,
        config: &Config,
        weights: &Weights<'_>,
        home: Home,
        layout: Layout,
    ) -> Result<Self> {
        let unsupported =
            |what: &str, problem: String| Error::Device { what: what.to_owned(), problem };
        if layout.backend != B::NAME {
            return Err(unsupported(
                "the layout",
                format!("it was planned for {}, and the device is {}'s", layout.backend, B::NAME),
            ));
        }
        let head_dim = config.head_dim() as u32;
        let tower = B::TowerKernels::load(device, kernels, head_dim)?;
        let mut missing: Vec<String> = tower.missing().into_iter().map(str::to_owned).collect();
        if !B::TowerKernels::has_attention(head_dim) {
            missing.push(B::TowerKernels::attention_kernel_name(head_dim));
        }
        if !missing.is_empty() {
            return Err(unsupported(
                "the image tower",
                format!("the kernels it needs are not written: {}", missing.join(", ")),
            ));
        }
        let mut matrices: Vec<(String, GgmlType, &Matrix<'_>)> = Vec::new();
        for (name, ty, m) in [
            (
                "mm.patch_merger",
                merger_device_type(weights.patch_merger.ty()),
                &weights.patch_merger,
            ),
            ("mm.1", weights.mm[0].ty(), &weights.mm[0]),
            ("mm.2", weights.mm[1].ty(), &weights.mm[1]),
        ] {
            matrices.push((name.to_owned(), ty, m));
        }
        for (l, b) in weights.blocks.iter().enumerate() {
            for (part, m) in [
                ("attn_q", &b.q),
                ("attn_k", &b.k),
                ("attn_v", &b.v),
                ("attn_out", &b.out),
                ("ffn_gate", &b.gate),
                ("ffn_up", &b.up),
                ("ffn_down", &b.down),
            ] {
                matrices.push((format!("v.blk.{l}.{part}"), m.ty(), m));
            }
        }
        for (name, ty, m) in &matrices {
            if !kernels.has_prefill_path(*ty, PrefillPath::F16) {
                return Err(unsupported(name, format!("{ty} has no tile kernel")));
            }
            if WeightRange::of(m.ty(), m.bytes()).path(Some(PrefillPath::F16)).is_none() {
                return Err(unsupported(name, "a weight is beyond the range of f16".to_owned()));
            }
        }
        let plan = Plan::new(config, &MatrixTypes::of(weights), &layout)?;
        // The f32 rows that come from plain buffers (the attended rows, the merged rows, the
        // merger's output) are not padded; a matrix that expects padding would read across
        // rows. Refuse it by name rather than compute quiet nonsense.
        let (e, merged) = (config.n_embd as u32, config.merged_width() as u32);
        if plan.merger_inputs() != merged {
            return Err(unsupported(
                "mm.patch_merger",
                format!(
                    "its inputs are padded from {merged} to {}, and the merged rows are not padded",
                    plan.merger_inputs()
                ),
            ));
        }
        if plan.merger_out_inputs() != e {
            return Err(unsupported(
                "mm.1",
                format!(
                    "its inputs are padded from {e} to {}, and the merger's output rows are not padded",
                    plan.merger_out_inputs()
                ),
            ));
        }
        for unit in plan.units() {
            if let UnitKind::Block(l, b) = &unit.kind
                && b.out.n_in != e
            {
                return Err(unsupported(
                    &format!("v.blk.{l}.attn_out"),
                    format!(
                        "its inputs are padded from {e} to {}, and the attended rows are not padded",
                        b.out.n_in
                    ),
                ));
            }
        }
        if !config.n_out.is_multiple_of(4) {
            return Err(unsupported(
                "the output rows",
                format!(
                    "they are {} values wide, not a multiple of 4, and the gather reads four at a time",
                    config.n_out
                ),
            ));
        }
        // The pipelines are made now, not by the first image.
        tower.prepare()?;
        let spans = plan.units().iter().map(|u| (u.at, u.bytes)).collect();
        let placed =
            Placed::new(device, home, plan.image_bytes(), plan.slot_bytes(), spans, |u, bytes| {
                plan.write_unit(config, weights, &plan.units()[u], bytes)
            })?;
        let d = config.head_dim() as f32;
        let step = config.rope_base.powf(-2.0 / (config.head_dim() / 2) as f32);
        let odd = config.rope_base.powf(-2.0 / d);
        Ok(Self {
            device: device.clone(),
            config: config.clone(),
            kernels: kernels.clone(),
            tower,
            plan,
            layout,
            placed,
            step,
            odd,
            scale: 1.0 / d.sqrt(),
        })
    }

    pub fn device(&self) -> &B::Device {
        &self.device
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn home(&self) -> Home {
        self.placed.home()
    }

    /// The layout of the weights.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The VRAM the weights hold between images.
    pub fn vram_bytes(&self) -> u64 {
        self.placed.vram_bytes()
    }

    /// The page-locked RAM the weights hold.
    pub fn pinned_bytes(&self) -> u64 {
        self.placed.pinned_bytes()
    }

    /// What the attention of this tower runs on, for the load log.
    pub fn attention_note(&self) -> String {
        self.tower.attention_note()
    }

    /// The layout of a scratch for images of up to `max_cells` merged cells and `max_prompt_rows`
    /// output rows.
    pub fn scratch_plan(&self, max_cells: u32, max_prompt_rows: u32) -> ScratchPlan {
        ScratchPlan::new(&self.config, &self.plan, &self.layout, max_cells, max_prompt_rows)
    }

    /// A scratch for images of up to `max_cells` merged cells and `max_prompt_rows` output rows.
    pub fn scratch(&self, max_cells: u32, max_prompt_rows: u32) -> Result<Scratch<B>> {
        let plan = self.scratch_plan(max_cells, max_prompt_rows);
        Ok(Scratch { buffer: B::DeviceBuffer::new(&self.device, plan.bytes)?, plan })
    }

    /// The inputs of an image of normalised pixels (three `f32` a pixel, both sides multiples
    /// of [`Config::align`]) and its order.
    pub fn inputs(&self, pixels: &[f32], width: usize, height: usize) -> Result<(Inputs, Order)> {
        let (rows, order) = patch_rows(&self.config, pixels, width, height)?;
        let n_in = self.plan.patch_inputs() as usize;
        Ok((Inputs::new(&rows, self.config.patch_len(), n_in, &order), order))
    }

    /// Units `range` of the pass of an image of `pw` x `ph` patches (see [`Plan::units`]), as
    /// `crate::qwen3vl::DeviceTower::enqueue_range`: its inputs must be in the scratch before
    /// the first unit, and `out` takes the `(pw / 2) * (ph / 2) + ph / 2 - 1` rows of
    /// [`Config::n_out`] values from the adapter's last unit on.
    ///
    /// # Safety
    ///
    /// `out` must address the rows' `f32` values on this device, alive until the pass has
    /// run, and the scratch must stay alive and untouched until then.
    pub unsafe fn enqueue_range(
        &mut self,
        stream: &B::Stream,
        scratch: &Scratch<B>,
        (pw, ph): (u32, u32),
        out: DevicePtr,
        range: std::ops::Range<usize>,
    ) -> Result<()> {
        let rows = (pw / 2).checked_mul(ph / 2).filter(|r| {
            *r > 0
                && *r <= scratch.max_cells()
                && pw.is_multiple_of(2)
                && ph.is_multiple_of(2)
                && r.checked_add(ph / 2 - 1).is_some_and(|n| n <= scratch.max_prompt_rows())
        });
        let Some(cells) = rows else {
            return Err(Error::Device {
                what: "an image".to_owned(),
                problem: format!(
                    "{pw} x {ph} patches; the scratch takes even sides, 1 to {} cells and at \
                     most {} rows",
                    scratch.max_cells(),
                    scratch.max_prompt_rows()
                ),
            });
        };
        let same = scratch.buffer.device().ordinal() == self.device.ordinal()
            && scratch.plan == self.scratch_plan(scratch.max_cells(), scratch.max_prompt_rows());
        if !same {
            return Err(Error::Device {
                what: "a scratch".to_owned(),
                problem: "it was made for another device or another projector".to_owned(),
            });
        }
        let prompt_rows = cells + ph / 2 - 1;
        let pass = Pass { scratch, patches: 4 * cells, cells, rows: prompt_rows, out };
        let units = self.plan.units();
        self.placed.run(stream, range, |u, base| self.run_unit(stream, &pass, &units[u], base))
    }

    /// The pass of one image of normalised pixels, waited for: the inputs written, the pass,
    /// the rows read back. For tests and measurements.
    pub fn encode(
        &mut self,
        stream: &B::Stream,
        scratch: &Scratch<B>,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Rows> {
        let (inputs, order) = self.inputs(pixels, width, height)?;
        let n_out = self.config.n_out;
        let cells = order.cells();
        let rows = order.n_tokens();
        if cells > scratch.max_cells() as usize || rows > scratch.max_prompt_rows() as usize {
            return Err(Error::Image {
                width,
                height,
                problem: format!(
                    "gives {rows} rows (at most {} cells and {} rows)",
                    scratch.max_cells(),
                    scratch.max_prompt_rows()
                ),
            });
        }
        scratch.write_inputs(&inputs)?;
        let out = B::DeviceBuffer::new(&self.device, (rows * n_out * 4) as u64)?;
        let units = self.plan.units().len();
        let grid = (order.pw as u32, order.ph as u32);
        // SAFETY: `out` holds the rows and outlives the pass, which is waited for below.
        unsafe { self.enqueue_range(stream, scratch, grid, out.ptr(), 0..units)? };
        stream.synchronize()?;
        let mut bytes = vec![0u8; rows * n_out * 4];
        out.read(0, &mut bytes)?;
        let data = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        Ok(Rows { nx: order.cols(), ny: order.lines(), width: n_out, data })
    }

    /// The residual after the stem and `blocks` blocks (`0`: after the stem, `v.pre_ln`
    /// included), as rows of the tower's width in the tower's order. For tests.
    pub fn residual_after(
        &mut self,
        stream: &B::Stream,
        scratch: &Scratch<B>,
        pixels: &[f32],
        width: usize,
        height: usize,
        blocks: usize,
    ) -> Result<Vec<f32>> {
        let (inputs, order) = self.inputs(pixels, width, height)?;
        scratch.write_inputs(&inputs)?;
        let grid = (order.pw as u32, order.ph as u32);
        // SAFETY: the units of the stem and the blocks write nothing to `out`.
        unsafe { self.enqueue_range(stream, scratch, grid, DevicePtr::NULL, 0..1 + blocks)? };
        stream.synchronize()?;
        let mut bytes = vec![0u8; order.n_patches() * self.config.n_embd * 4];
        scratch.buffer.read(scratch.plan.x.start, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The time the uploads of all units take in the RAM home (`None` in the VRAM home).
    pub fn upload_time(&mut self) -> Result<Option<std::time::Duration>> {
        self.placed.upload_time(&self.device)
    }

    fn heads(&self, patches: u32) -> HeadShape {
        HeadShape {
            n_head: self.config.n_head as u32,
            head_dim: self.config.head_dim() as u32,
            n_patches: patches,
        }
    }

    /// # Safety
    ///
    /// `w`, `act` and `y` as [`ares_gpu::Kernels::matmul`] wants them for `m` and `n_rows`.
    unsafe fn matmul(
        &self,
        stream: &B::Stream,
        m: &MatrixAt,
        w: DevicePtr,
        act: DevicePtr,
        y: DevicePtr,
        n_rows: u32,
    ) -> Result<()> {
        // SAFETY: the caller's guarantee.
        unsafe {
            self.kernels.matmul(
                stream,
                m.ty,
                PrefillPath::F16,
                w.into(),
                act,
                y,
                m.n_in,
                m.n_out,
                n_rows,
            )?;
        }
        Ok(())
    }

    /// Enqueues the work of one unit whose weights lie at `base`.
    fn run_unit(
        &self,
        stream: &B::Stream,
        pass: &Pass<'_, B>,
        unit: &Unit,
        base: DevicePtr,
    ) -> Result<()> {
        let c = &self.config;
        let s = pass.scratch;
        let (e, eps) = (c.n_embd as u32, c.eps);
        let w = |at: u64| base.offset(at);
        let (x, heads, attended) = (s.at(&s.plan.x), s.at(&s.plan.heads), s.at(&s.plan.attended));
        let (act, wide, act_ff, y) =
            (s.at(&s.plan.act), s.at(&s.plan.wide), s.at(&s.plan.act_ff), s.at(&s.plan.y));
        let (places, gather, row_index) =
            (s.at(&s.plan.places), s.at(&s.plan.gather), s.at(&s.plan.row_index));
        let row = |p0: u32| u64::from(p0) * u64::from(e) * 4;
        // Every launch below reads and writes regions of the scratch, which its plan sized for
        // `pass.cells <= scratch.max_cells()` cells and `pass.rows <= max_prompt_rows`, weights
        // at `base`, where the plan laid the unit out, and `pass.out`, which holds the rows
        // (the caller's guarantee).
        match &unit.kind {
            // SAFETY: as said above.
            UnitKind::Stem(st) => unsafe {
                let n_in = st.patch.n_in;
                self.kernels.prepare_prefill_activations(
                    stream,
                    PrefillPath::F16,
                    attended,
                    heads,
                    n_in,
                    pass.patches,
                )?;
                self.matmul(stream, &st.patch, w(st.patch.at), heads, x, pass.patches)?;
                if let Some(pre) = st.pre_ln {
                    self.kernels.rms_norm_f32(stream, x, w(pre), x, e, pass.patches, eps)?;
                }
            },
            // SAFETY: as said above.
            UnitKind::Block(_, b) => unsafe {
                let shape = self.heads(pass.patches);
                for (p0, n) in groups(pass.patches) {
                    let xg = x.offset(row(p0));
                    self.tower.rms_norm_f16(stream, xg, w(b.ln1), act, e, b.q.n_in, n, eps)?;
                    let plane = u64::from(n) * u64::from(e) * 4;
                    for (i, m) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
                        self.matmul(stream, m, w(m.at), act, wide.offset(i as u64 * plane), n)?;
                    }
                    self.tower.rotate_2d(
                        stream, wide, heads, places, shape, p0, n, self.step, self.odd,
                    )?;
                }
                self.tower.attention(stream, heads, attended, shape, self.scale)?;
                for (p0, n) in groups(pass.patches) {
                    let xg = x.offset(row(p0));
                    let attended_g = attended.offset(row(p0));
                    self.kernels.prepare_prefill_activations(
                        stream,
                        PrefillPath::F16,
                        attended_g,
                        act,
                        b.out.n_in,
                        n,
                    )?;
                    self.matmul(stream, &b.out, w(b.out.at), act, y, n)?;
                    self.kernels.add_to_f32(stream, xg, xg, y, n * e)?;
                    self.tower.rms_norm_f16(stream, xg, w(b.ln2), act, e, b.gate.n_in, n, eps)?;
                    let ff = c.n_ff as u32;
                    let plane = u64::from(n) * u64::from(ff) * 4;
                    for (i, m) in [&b.gate, &b.up].into_iter().enumerate() {
                        self.matmul(stream, m, w(m.at), act, wide.offset(i as u64 * plane), n)?;
                    }
                    self.tower.gate_f16(
                        stream,
                        wide,
                        wide.offset(plane),
                        act_ff,
                        ff,
                        b.down.n_in,
                        n,
                    )?;
                    self.matmul(stream, &b.down, w(b.down.at), act_ff, y, n)?;
                    self.kernels.add_to_f32(stream, xg, xg, y, n * e)?;
                }
            },
            // SAFETY: as said above.
            UnitKind::Adapter(p) => unsafe {
                let r = pass.cells;
                let e_u32 = e;
                let adapter = c.n_adapter as u32;
                let out_w = c.n_out as u32;
                match p.stage {
                    0 => {
                        if p.input_norm.is_some() {
                            if let Some(pre) = p.post_ln {
                                self.kernels.rms_norm_f32(
                                    stream,
                                    x,
                                    w(pre),
                                    x,
                                    e_u32,
                                    pass.patches,
                                    eps,
                                )?;
                            }
                            if let Some(norm) = p.input_norm {
                                self.kernels.rms_norm_f32(
                                    stream,
                                    x,
                                    w(norm),
                                    x,
                                    e_u32,
                                    pass.patches,
                                    eps,
                                )?;
                            }
                            self.tower.gather(stream, x, attended, gather, pass.patches, e_u32)?;
                            self.kernels.prepare_prefill_activations(
                                stream,
                                PrefillPath::F16,
                                attended,
                                heads,
                                self.plan.merger_inputs(),
                                r,
                            )?;
                        }
                        let part_out = x.offset(s.plan.stage0_part);
                        self.matmul(stream, &p.matrix, w(p.matrix.at), heads, part_out, r)?;
                        self.tower.place(
                            stream,
                            part_out,
                            x,
                            DevicePtr::NULL,
                            r,
                            p.matrix.n_out,
                            e_u32,
                            p.rows.start,
                        )?;
                        if p.last {
                            self.kernels.prepare_prefill_activations(
                                stream,
                                PrefillPath::F16,
                                x,
                                heads,
                                self.plan.merger_out_inputs(),
                                r,
                            )?;
                        }
                    }
                    1 => {
                        let part_out = attended.offset(s.plan.stage1_part);
                        self.matmul(stream, &p.matrix, w(p.matrix.at), heads, part_out, r)?;
                        self.tower.place(
                            stream,
                            part_out,
                            attended,
                            DevicePtr::NULL,
                            r,
                            p.matrix.n_out,
                            adapter,
                            p.rows.start,
                        )?;
                        if p.last {
                            let bias = w(p.zero_bias.expect("the last part of mm.1 holds it"));
                            self.tower.gelu_f16(
                                stream,
                                attended,
                                bias,
                                heads,
                                adapter,
                                self.plan.gelu_inputs(),
                                r,
                            )?;
                        }
                    }
                    _ => {
                        let part_out = x.offset(s.plan.stage2_part);
                        self.matmul(stream, &p.matrix, w(p.matrix.at), heads, part_out, r)?;
                        self.tower.place(
                            stream,
                            part_out,
                            x,
                            DevicePtr::NULL,
                            r,
                            p.matrix.n_out,
                            out_w,
                            p.rows.start,
                        )?;
                        if p.last {
                            let brk = w(p.img_break.expect("the last part of mm.2 holds it"));
                            let dst = x.offset(u64::from(r) * u64::from(out_w) * 4);
                            self.tower.place(
                                stream,
                                brk,
                                dst,
                                DevicePtr::NULL,
                                1,
                                out_w,
                                out_w,
                                0,
                            )?;
                            self.tower.gather(stream, x, pass.out, row_index, pass.rows, out_w)?;
                        }
                    }
                }
            },
        }
        Ok(())
    }
}
