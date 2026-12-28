//! Muse Glimmer's tower on one device: an image's patch rows in, the adapter's rows of the
//! language model's width out, in a buffer on the device.
//!
//! The pass is the reference's ([`crate::muse_glimmer::vision::reference`]) on the kernels of
//! either backend, through `ares-gpu` as Qwen's tower (`crate::qwen3vl::DeviceTower`), with
//! its homes of the weights ([`Home`], shared: `crate::vision::placed`) and its groups of
//! [`GROUP_PATCHES`] patches for a block's row-by-row work. What differs is Glimmer's:
//!
//! - the patches are in the window order ([`Order`]); the host hands each patch's place in the
//!   image to the kernels that need it (the learned positions, the rotation) and the gather
//!   that puts the patch rows of the last norm into the merged rows;
//! - the norm after the positions (`v.pre_ln`) in `f32`, in place: it is the residual;
//! - query, key and value are three products into three planes, rotated by ggml's 2D
//!   rotation of neighbouring pairs;
//! - the sparse layers attend window by window ([`ares_gpu::TowerKernels::attention_window`]
//!   over each window's range of rows), every fourth and the last over the whole image;
//! - the exact GELU, and the adapter's three matrices without biases.

use ares_gpu::DeviceBuffer as _;
use ares_gpu::{
    Device as _, DevicePtr, Gpu, HeadShape, Kernels as _, PrefillPath, Stream as _,
    TowerKernels as _, WeightRange,
};

use crate::muse_glimmer::vision::config::Config;
use crate::muse_glimmer::vision::image::{Order, patch_rows};
use crate::muse_glimmer::vision::plan::{
    MatrixTypes, Plan, ScratchPlan, Unit, UnitKind, mm0_device_type,
};
use crate::muse_glimmer::vision::reference::{Rows, rotation_step};
use crate::muse_glimmer::vision::weights::Weights;
use crate::qwen3vl::Home;
use crate::qwen3vl::device::plan::{GROUP_PATCHES, Layout, MatrixAt};
use crate::qwen3vl::error::{Error, Result};
use crate::vision::placed::Placed;

/// The activations of one image, on the device, for images of up to [`Scratch::max_rows`]
/// rows. A pass reads its image's inputs from the scratch ([`Scratch::write_inputs`]).
#[derive(Debug)]
pub struct Scratch<B: Gpu> {
    buffer: B::DeviceBuffer,
    plan: ScratchPlan,
}

/// What the host writes into a scratch before a pass: the patch rows (padded to the patch
/// matrix's inputs), the place of every patch and the gather into the merged rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    pub rows: Vec<u8>,
    pub places: Vec<u8>,
    pub gather: Vec<u8>,
}

impl Inputs {
    /// The inputs of patch rows of `n` values in `order`, padded to `n_in` values a row.
    pub fn new(rows: &[f32], n: usize, n_in: usize, order: &Order) -> Self {
        let mut padded = Vec::with_capacity(order.n_patches() * n_in * 4);
        for row in rows.chunks_exact(n) {
            padded.extend(row.iter().flat_map(|v| v.to_le_bytes()));
            padded.resize(padded.len() + (n_in - n) * 4, 0);
        }
        Self {
            rows: padded,
            places: order
                .places
                .iter()
                .flat_map(|&(x, y)| [x.to_le_bytes(), y.to_le_bytes()])
                .flatten()
                .collect(),
            gather: order.gather.iter().flat_map(|i| i.to_le_bytes()).collect(),
        }
    }
}

impl<B: Gpu> Scratch<B> {
    /// The largest image, in output rows.
    pub fn max_rows(&self) -> u32 {
        self.plan.max_rows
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
            && inputs.gather.len() as u64 <= p.gather.end - p.gather.start;
        if !fits {
            return Err(Error::Device {
                what: "an image".to_owned(),
                problem: "its inputs do not fit the scratch".to_owned(),
            });
        }
        self.buffer.write(p.attended.start, &inputs.rows)?;
        self.buffer.write(p.places.start, &inputs.places)?;
        self.buffer.write(p.gather.start, &inputs.gather)?;
        Ok(())
    }

    /// Where a pass may write its rows when its caller has no buffer of its own for them:
    /// over the input, which the adapter's last units no longer read. They stay until the
    /// next pass starts.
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
    pw: u32,
    ph: u32,
    rows: u32,
    patches: u32,
    /// The rows of every window: (first, count).
    windows: Vec<(u32, u32)>,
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
    /// The factor between the angles of neighbouring pairs of the rotation.
    step: f32,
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
    /// Lays the weights of a projector out on `device` in `home`, as
    /// `crate::qwen3vl::DeviceTower::load` does. Refused for a matrix whose type has no tile
    /// kernel, whose weights are beyond the range of f16, or a head size the attention has no
    /// kernel for.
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
        if !B::TowerKernels::has_attention(head_dim) {
            return Err(unsupported(
                "the attention",
                format!("heads of {head_dim} values have no kernel"),
            ));
        }
        let tower = B::TowerKernels::load(device, kernels, head_dim)?;
        let mut matrices: Vec<(String, _, _)> = Vec::new();
        for (i, m) in weights.mm.iter().enumerate() {
            let ty = if i == 0 { mm0_device_type(m.ty()) } else { m.ty() };
            matrices.push((format!("mm.{i}"), ty, *m));
        }
        for (l, b) in weights.blocks.iter().enumerate() {
            for (part, layer) in [
                ("attn_q", &b.q),
                ("attn_k", &b.k),
                ("attn_v", &b.v),
                ("attn_out", &b.out),
                ("ffn_up", &b.up),
                ("ffn_down", &b.down),
            ] {
                matrices.push((format!("v.blk.{l}.{part}"), layer.weight.ty(), layer.weight));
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
        // The pipelines are made now, not by the first image.
        tower.prepare()?;
        let spans = plan.units().iter().map(|u| (u.at, u.bytes)).collect();
        let placed =
            Placed::new(device, home, plan.image_bytes(), plan.slot_bytes(), spans, |u, bytes| {
                plan.write_unit(config, weights, &plan.units()[u], bytes)
            })?;
        Ok(Self {
            device: device.clone(),
            config: config.clone(),
            kernels: kernels.clone(),
            tower,
            plan,
            layout,
            placed,
            step: rotation_step(config),
            scale: 1.0 / (config.head_dim() as f32).sqrt(),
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

    /// The layout of a scratch for images of up to `max_rows` rows.
    pub fn scratch_plan(&self, max_rows: u32) -> ScratchPlan {
        ScratchPlan::new(&self.config, &self.plan, &self.layout, max_rows)
    }

    /// A scratch for images of up to `max_rows` rows.
    pub fn scratch(&self, max_rows: u32) -> Result<Scratch<B>> {
        let plan = self.scratch_plan(max_rows);
        Ok(Scratch { buffer: B::DeviceBuffer::new(&self.device, plan.bytes)?, plan })
    }

    /// The inputs of an image of normalised pixels (three `f32` a pixel, both sides multiples
    /// of [`Config::align`]) and its grid of patches.
    pub fn inputs(&self, pixels: &[f32], width: usize, height: usize) -> Result<(Inputs, Order)> {
        let (rows, order) = patch_rows(&self.config, pixels, width, height)?;
        let n_in = self.plan.patch_inputs() as usize;
        Ok((Inputs::new(&rows, self.config.patch_len(), n_in, &order), order))
    }

    /// Units `range` of the pass of an image of `pw` x `ph` patches (see [`Plan::units`]), as
    /// `crate::qwen3vl::DeviceTower::enqueue_range`: its inputs must be in the scratch before
    /// the first unit, and `out` takes the rows (`pw / 2 * ph / 2` of [`Config::n_out`]) from
    /// the adapter's last units on.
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
        let rows = (pw / 2).checked_mul(ph / 2);
        let rows =
            rows.filter(|r| *r > 0 && *r <= scratch.max_rows() && pw % 2 == 0 && ph % 2 == 0);
        let Some(rows) = rows else {
            return Err(Error::Device {
                what: "an image".to_owned(),
                problem: format!(
                    "{pw} x {ph} patches; the scratch takes even sides and 1 to {} rows",
                    scratch.max_rows()
                ),
            });
        };
        let same = scratch.buffer.device().ordinal() == self.device.ordinal()
            && scratch.plan == self.scratch_plan(scratch.max_rows());
        if !same {
            return Err(Error::Device {
                what: "a scratch".to_owned(),
                problem: "it was made for another device or another projector".to_owned(),
            });
        }
        let order = Order::new(pw as usize, ph as usize, self.config.window());
        let windows =
            order.windows.iter().map(|w| (w.start as u32, (w.end - w.start) as u32)).collect();
        let pass = Pass { scratch, pw, ph, rows, patches: 4 * rows, windows, out };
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
        let rows = order.n_rows();
        if rows > scratch.max_rows() as usize {
            return Err(Error::Image {
                width,
                height,
                problem: format!("gives {rows} rows, the scratch takes {}", scratch.max_rows()),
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
        Ok(Rows { nx: order.pw / 2, ny: order.ph / 2, width: n_out, data })
    }

    /// The residual after the first `blocks` blocks of the pass of an image (`0`: after the
    /// stem), as rows of the tower's width in the tower's order. For tests.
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
                // A projector with factors is refused when its file is read.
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
        let (places, gather) = (s.at(&s.plan.places), s.at(&s.plan.gather));
        let row = |p0: u32| u64::from(p0) * u64::from(e) * 4;
        let f16 = PrefillPath::F16;
        // Every launch below reads and writes regions of the scratch, which its plan sized for
        // `pass.rows <= scratch.max_rows()` rows, weights at `base`, where the plan laid the
        // unit out, and `pass.out`, which holds the rows (the caller's guarantee).
        match &unit.kind {
            // SAFETY: as said above.
            UnitKind::Stem(st) => unsafe {
                let n_in = st.patch.n_in;
                self.kernels.prepare_prefill_activations(
                    stream,
                    f16,
                    attended,
                    heads,
                    n_in,
                    pass.patches,
                )?;
                self.matmul(stream, &st.patch, w(st.patch.at), heads, x, pass.patches)?;
                let side = c.table_side as u32;
                self.tower.positions_at(
                    stream,
                    x,
                    w(st.table),
                    places,
                    e,
                    side,
                    pass.pw,
                    pass.ph,
                )?;
                let (weight, bias) = (w(st.pre_ln.weight), w(st.pre_ln.bias));
                self.kernels.layer_norm_f32(stream, x, weight, bias, x, e, pass.patches, eps)?;
            },
            // SAFETY: as said above.
            UnitKind::Block(l, b) => unsafe {
                let shape = self.heads(pass.patches);
                for (p0, n) in groups(pass.patches) {
                    let xg = x.offset(row(p0));
                    let (weight, bias) = (w(b.ln1.weight), w(b.ln1.bias));
                    self.tower.norm_f16(stream, xg, weight, bias, act, e, 1, n, eps)?;
                    let plane = u64::from(n) * u64::from(e) * 4;
                    for (i, m) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
                        self.matmul(stream, m, w(m.at), act, wide.offset(i as u64 * plane), n)?;
                    }
                    let bias = w(b.qkv_bias);
                    self.tower.rotate_planes(
                        stream, wide, bias, heads, places, shape, p0, n, self.step,
                    )?;
                }
                if c.is_global(*l) {
                    self.tower.attention_window(
                        stream,
                        heads,
                        attended,
                        shape,
                        0,
                        pass.patches,
                        self.scale,
                    )?;
                } else {
                    for &(first, count) in &pass.windows {
                        self.tower.attention_window(
                            stream, heads, attended, shape, first, count, self.scale,
                        )?;
                    }
                }
                for (p0, n) in groups(pass.patches) {
                    let xg = x.offset(row(p0));
                    self.kernels.prepare_prefill_activations(
                        stream,
                        f16,
                        attended.offset(row(p0)),
                        act,
                        e,
                        n,
                    )?;
                    self.matmul(stream, &b.out, w(b.out.at), act, y, n)?;
                    self.tower.residual(stream, xg, y, w(b.out_bias), e, n)?;
                    let (weight, bias) = (w(b.ln2.weight), w(b.ln2.bias));
                    self.tower.norm_f16(stream, xg, weight, bias, act, e, 1, n, eps)?;
                    self.matmul(stream, &b.up, w(b.up.at), act, wide, n)?;
                    let ff = c.n_ff as u32;
                    self.tower.gelu_erf_f16(
                        stream,
                        wide,
                        w(b.up_bias),
                        act_ff,
                        ff,
                        b.down.n_in,
                        n,
                    )?;
                    self.matmul(stream, &b.down, w(b.down.at), act_ff, y, n)?;
                    self.tower.residual(stream, xg, y, w(b.down_bias), e, n)?;
                }
            },
            // SAFETY: as said above.
            UnitKind::Adapter(p) => unsafe {
                // The merged rows: the patch rows gathered into `attended` (four patches side
                // by side a row), normalised into `heads`; each part's output behind them in
                // `heads`, placed into `attended`; the GELU of a whole matrix's output into `x`,
                // the input of the next matrix. The last matrix's parts go to `out`.
                let r = pass.rows;
                let part_out = heads.offset(s.plan.part_out);
                if let Some(norm) = p.post_ln {
                    self.tower.gather(stream, x, attended, gather, pass.patches, e)?;
                    let (weight, bias) = (w(norm.weight), w(norm.bias));
                    self.tower.norm_f16(stream, attended, weight, bias, heads, e, 4, r, eps)?;
                }
                let input = if p.stage == 0 { heads } else { x };
                self.matmul(stream, &p.matrix, w(p.matrix.at), input, part_out, r)?;
                let n = p.matrix.n_out;
                let (dst, width) = match p.stage {
                    2 => (pass.out, c.n_out as u32),
                    _ => (attended, c.n_adapter as u32),
                };
                self.tower.place(
                    stream,
                    part_out,
                    dst,
                    DevicePtr::NULL,
                    r,
                    n,
                    width,
                    p.rows.start,
                )?;
                if p.stage < 2 && p.last {
                    let n_pad = self.plan.adapter_inputs();
                    self.tower.gelu_erf_f16(
                        stream,
                        attended,
                        DevicePtr::NULL,
                        x,
                        width,
                        n_pad,
                        r,
                    )?;
                }
            },
        }
        Ok(())
    }
}
