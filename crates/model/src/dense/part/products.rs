//! The products of a part's matrices: which kernel family multiplies a matrix
//! at how many rows, the forms its input is prepared in, the fused norms and
//! activations that prepare them, and the merge of a half block's result into
//! the residual stream.

use ares_cuda::{MAX_BATCH, WeightRange};
use ares_gpu::{
    Activation, ActivationForm, DevicePtr, Gpu, Lent, Precision, PrefillPath, WeightLayout,
};
use ares_gpu::{Kernels as _, LayerKernels as _, Stream as _};
use ares_quant::act;
use ares_runtime::ModelError;

use super::super::choose::{decode_in_batches, file_path};
use super::super::load::{Mat, RecurrentW};
use super::profile::Phase;
use super::{Part, StepEnv};
use crate::blocks::invalid;
use crate::pipeline::weights::NO_LORA;

/// The prepared forms of an input that the products of a group of matrices
/// read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Forms {
    /// Quantized, all rows in one layout at `act_q`.
    pub(super) int8: bool,
    /// Quantized launch by launch, for the decode kernels in several
    /// launches ([`Part::in_batches`]).
    pub(super) batched: bool,
    /// f16, at `act_h`.
    pub(super) f16: bool,
    /// Two terms of FP4, at `act_h`: alone, for a group whose every matrix takes the FP4 product
    /// (`Kernels::takes_fp4`).
    pub(super) fp4: bool,
}

/// What a merge has prepared of an input already.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Prepared {
    /// All rows quantized in one layout at `act_q`, with their f32 copy.
    pub(super) int8: bool,
    /// All rows as f16 at `act_h`.
    pub(super) f16: bool,
}

/// What the merge of a tensor split left of the norm of the rows being
/// enqueued, for the half block that reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Normed {
    /// Nothing: the half block normalises the residual stream itself.
    #[default]
    No,
    /// The normalised rows.
    Rows,
    /// The normalised rows as the activations the half's products read.
    Prepared(Prepared),
}

impl<B: Gpu> Part<B> {
    // --- products ----------------------------------------------------------------

    /// Which kernel family multiplies the matrix `m` in the file's layout
    /// with `n` rows: `None` for the decode kernels. A float matrix takes
    /// only what the size of its weights leaves of the tile kernels
    /// (`WeightRange`, found when the model was loaded).
    pub(super) fn path(&self, m: &Mat, n: u32) -> Result<Option<PrefillPath>, ModelError> {
        Ok(m.range.path(file_path::<B>(&self.kernels, self.opts.precision, m.ty, n)?))
    }

    /// Whether the products of `mats` with `n` rows are taken, for those in
    /// the file's layout, by the decode kernels in several launches of up to
    /// [`MAX_BATCH`] rows each: a window of a few more rows than one launch
    /// takes, where every such matrix's decode kernel still beats its
    /// tensor-core kernel. Where that is, is not decided here:
    /// `Kernels::decode_kernel_rows` says it per weight type. (The tile
    /// kernels of the file's layout decode a whole matrix whatever the rows.
    /// On Qwen3.8-27B over an RTX 4070 and an RTX 3060 that is a step of about
    /// 80 ms from 9 to 24 rows, while the decode kernels take 36 ms for 8. A
    /// matrix in its device layout has no such gap.) The decision is the
    /// group's: the matrices that read the same input are all multiplied in
    /// launches or none. A float matrix with a weight beyond the range of
    /// f16 (`WeightRange::Beyond`) has no other kernel, so its group takes
    /// the launches for any number of rows above one launch's.
    ///
    /// A step whose rows are all generated (single rows and draft windows,
    /// `Part::generating`) takes the launches too, whatever the types, with
    /// the fast kernels: a row of a window must be multiplied by the kernel
    /// that multiplies it alone, and that is the decode kernel.
    pub(super) fn in_batches(&self, mats: &[&Mat], n: u32) -> bool {
        let file = || mats.iter().filter(|m| m.layout == WeightLayout::File);
        let fast = matches!(self.opts.precision, Precision::Fast);
        file().next().is_some()
            && (decode_in_batches::<B>(self.opts.precision, file().map(|m| m.ty), n)
                || (n > MAX_BATCH && fast && self.generating)
                || (n > MAX_BATCH && file().any(|m| m.range == WeightRange::Beyond)))
    }

    /// The forms of an input of `n` rows that the products with `mats` read.
    pub(super) fn forms(&self, mats: &[&Mat], n: u32) -> Result<Forms, ModelError> {
        let batched = self.in_batches(mats, n);
        let mut forms = Forms { batched, ..Forms::default() };
        let takes_fp4 =
            |m: &&Mat| m.layout == WeightLayout::File && self.kernels.takes_fp4(m.ty, m.n_in, n);
        if !batched && self.opts.precision == Precision::Fast && mats.iter().all(takes_fp4) {
            forms.fp4 = !mats.is_empty();
            return Ok(forms);
        }
        for m in mats {
            match m.layout {
                WeightLayout::Device => forms.f16 = true,
                WeightLayout::File if batched => {}
                WeightLayout::File => match self.path(m, n)? {
                    None | Some(PrefillPath::Int8) => forms.int8 = true,
                    Some(PrefillPath::F16 | PrefillPath::F16Flush) => forms.f16 = true,
                },
            }
        }
        Ok(forms)
    }

    /// The rows of each launch that writes or reads the quantized activations
    /// of `n` rows of `n_in` values, and where that launch's activations are:
    /// all rows at `act_q`, or, for a group of matrices that [`Part::in_batches`]
    /// decided on (`batched`, the group's decision, not any one matrix's), the
    /// first row, rows and place of every launch.
    pub(super) fn act_ranges(
        &self,
        batched: bool,
        n_in: u32,
        n: u32,
    ) -> impl Iterator<Item = (u32, u32, DevicePtr)> + use<B> {
        let act_q = self.at(self.s.act_q);
        let per = if batched { MAX_BATCH } else { n.max(1) };
        let stride = B::Kernels::quantized_activation_bytes(n_in, per).next_multiple_of(64);
        (0..n.div_ceil(per))
            .map(move |b| (b * per, per.min(n - b * per), act_q.offset(u64::from(b) * stride)))
    }

    /// Prepares `n` rows of `n_in` values at `x` for the products with
    /// `mats`: quantized into `act_q`, as f16 into `act_h`, or both, as their
    /// layouts and kernels ask. What `have` names is there already (a merge
    /// wrote it) and only the rest is made; with `have.int8` the rows are
    /// read from the copy in the quantized layout and `x` is not used.
    ///
    /// # Safety
    ///
    /// `x` must address `n * n_in` f32 values on the stream's device, unless
    /// `have.int8`; the scratch must hold what `have` names.
    pub(crate) unsafe fn prepare(
        &self,
        stream: &B::Stream,
        x: DevicePtr,
        n_in: u32,
        n: u32,
        mats: &[&Mat],
        have: Prepared,
    ) -> Result<(), ModelError> {
        let forms = self.forms(mats, n)?;
        self.prepared_for(forms);
        let (act_q, act_h) = (self.at(self.s.act_q), self.at(self.s.act_h));
        let rows = if have.int8 {
            // The f32 copy at the end of the quantized layout.
            let values = u64::from(n_in) * u64::from(n);
            act_q.offset(act::Layout::of(values).values_at)
        } else {
            x
        };
        if (forms.batched && (have.int8 || have.f16))
            || ((forms.int8 || forms.fp4) && have.f16 && !have.int8)
        {
            return Err(invalid(
                "a merge prepared activations in another form than the half block reads",
            ));
        }
        // SAFETY: the scratch buffers hold the prepared forms of the widest
        // input for the most rows; the rows are the caller's guarantee.
        unsafe {
            if forms.batched {
                for (first, count, act) in self.act_ranges(forms.batched, n_in, n) {
                    let at = rows.offset(u64::from(first) * u64::from(n_in) * 4);
                    self.kernels.quantize_activations(stream, at, act, n_in, count)?;
                }
            }
            if forms.int8 && !have.int8 {
                if n <= MAX_BATCH {
                    self.kernels.quantize_activations(stream, rows, act_q, n_in, n)?;
                } else {
                    self.kernels.prepare_prefill_activations(
                        stream,
                        PrefillPath::Int8,
                        rows,
                        act_q,
                        n_in,
                        n,
                    )?;
                }
            }
            if forms.f16 && !have.f16 {
                self.kernels.prepare_activations(
                    stream,
                    ActivationForm::F16,
                    rows,
                    act_h,
                    n_in,
                    n,
                )?;
            }
            if forms.fp4 {
                self.kernels.prepare_fp4(stream, rows, act_h, n_in, n)?;
            }
        }
        Ok(())
    }

    /// Notes what the products that follow read.
    fn prepared_for(&self, forms: Forms) {
        self.batched.set(forms.batched);
        self.fp4.set(forms.fp4);
    }

    /// The gated norm of the output `o` of a recurrent block with the gate
    /// `z`, `n` rows, prepared for the output projection in the one form it
    /// reads, by one fused kernel.
    ///
    /// # Safety
    ///
    /// `o` and `z` must address `n` rows of the block's value heads on the
    /// stream's device.
    pub(crate) unsafe fn gated_norm(
        &self,
        stream: &B::Stream,
        r: &RecurrentW,
        o: DevicePtr,
        z: DevicePtr,
        n: u32,
    ) -> Result<(), ModelError> {
        let shape = r.shape;
        let form = self.forms(&[&r.out], n)?;
        self.prepared_for(form);
        let weight = (self.w.at(r.ssm_norm), r.norm_heads);
        // An adapted output projection reads the gated norm's f32 values as its low-rank
        // delta's input; the fused kernels write them too when this matrix is adapted.
        let f32_out = (r.out.lora != crate::pipeline::weights::NO_LORA
            && self.lora_group_active(r.out.lora))
        .then_some(o);
        // SAFETY: the scratch holds either form of the widest input for the
        // most rows; the weight is in the arena.
        unsafe {
            if form.f16 && shape.n_v_heads <= B::LayerKernels::GATED_NORM_F16_MAX_HEADS {
                self.layers.gated_norm_f16(
                    stream,
                    self.recurrent_norm,
                    o,
                    z,
                    weight,
                    self.at(self.s.act_h),
                    n,
                    shape.n_v_heads,
                    shape.head_v_dim,
                    self.eps,
                    f32_out,
                )?;
                return Ok(());
            }
            for (first, rows, act) in self.act_ranges(form.batched, shape.value_dim(), n) {
                let at = u64::from(first) * u64::from(shape.value_dim()) * 4;
                let out = f32_out.map(|p| p.offset(at));
                self.layers.gated_norm_quant(
                    stream,
                    self.recurrent_norm,
                    o.offset(at),
                    z.offset(at),
                    weight,
                    act,
                    rows * shape.n_v_heads,
                    shape.head_v_dim,
                    self.eps,
                    out,
                )?;
            }
            // More heads than the fused kernel for f16 keeps: converted from
            // the copy the quantizing one left. So are the rows of FP4 products.
            if form.f16 || form.fp4 {
                let have = Prepared { int8: true, f16: false };
                self.prepare(stream, o, shape.value_dim(), n, &[&r.out], have)?;
            }
        }
        Ok(())
    }

    /// `silu(gate) * up` of `n` rows of `inner` values, prepared for the
    /// product with `down` in the one form it reads, by one fused kernel.
    ///
    /// # Safety
    ///
    /// `gate` and `up` must address `n * inner` f32 values on the stream's
    /// device.
    pub(crate) unsafe fn swiglu(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        inner: u32,
        n: u32,
        down: &Mat,
    ) -> Result<(), ModelError> {
        let forms = self.forms(&[down], n)?;
        self.prepared_for(forms);
        let plain = Activation::PLAIN;
        // SAFETY: the scratch holds either form of the widest input for the
        // most rows.
        unsafe {
            if forms.f16 && inner <= B::LayerKernels::HIDDEN_F16_MAX_WIDTH {
                self.layers.hidden_f16(
                    stream,
                    plain,
                    Some(gate),
                    up,
                    self.at(self.s.act_h),
                    n,
                    inner,
                )?;
                return Ok(());
            }
            for (first, rows, act) in self.act_ranges(forms.batched, inner, n) {
                let at = u64::from(first) * u64::from(inner) * 4;
                self.layers.hidden_quant(
                    stream,
                    plain,
                    Some(gate.offset(at)),
                    up.offset(at),
                    act,
                    rows * inner,
                )?;
            }
            // A wider row than the fused kernel for f16 keeps: converted from
            // the copy the quantizing one left. So are the rows of FP4 products.
            if forms.f16 || forms.fp4 {
                let have = Prepared { int8: true, f16: false };
                self.prepare(stream, gate, inner, n, &[down], have)?;
            }
        }
        Ok(())
    }

    /// The norm of the residual stream with `weight`, prepared for the
    /// products with `mats`. Under a tensor split the merge in front of the
    /// half block has normalised the rows already.
    ///
    /// # Safety
    ///
    /// `weight` must address `d` f32 values on the stream's device.
    pub(crate) unsafe fn normed_input(
        &mut self,
        env: &StepEnv<'_, B>,
        weight: DevicePtr,
        mats: &[&Mat],
    ) -> Result<(), ModelError> {
        let (stream, n) = (env.stream, env.dims.n_rows);
        let (x, xn) = (self.rows(self.s.x, self.d), self.rows(self.s.xn, self.d));
        // SAFETY: `x` and `xn` hold the step's rows, the scratch the prepared
        // forms of the widest input; the weight is the caller's guarantee.
        unsafe {
            match std::mem::take(&mut self.normed) {
                Normed::No => {
                    self.kernels.rms_norm_f32(stream, x, weight, xn, self.d, n, self.eps)?;
                    self.mark(stream, Phase::Layers)?;
                    self.prepare(stream, xn, self.d, n, mats, Prepared::default())
                }
                Normed::Rows => self.prepare(stream, xn, self.d, n, mats, Prepared::default()),
                Normed::Prepared(have) => self.prepare(stream, xn, self.d, n, mats, have),
            }
        }
    }

    /// `y = m x` for the `n` rows that [`Part::prepare`] or a fused kernel
    /// prepared, with `x` the plain f32 rows the products (and a LoRA delta) read.
    ///
    /// # Safety
    ///
    /// `x` must address `n * m.n_in` f32 values and `y` `n * m.n_out` f32 values on the
    /// stream's device.
    pub(crate) unsafe fn product(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        n: u32,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.product_weight(stream, m, n, y)? };
        // SAFETY: the caller's.
        unsafe { self.lora_add(stream, m, x, y, n) }
    }

    /// [`Part::product`] for the wanted rows of the output head, whose scales are those of
    /// the record rows `record`'s list of picked rows names.
    ///
    /// # Safety
    ///
    /// As [`Part::product`], with `record` addressing the step record on the device and `n`
    /// the number of its picked rows.
    pub(crate) unsafe fn product_picked(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        n: u32,
        y: DevicePtr,
        record: DevicePtr,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.product_weight(stream, m, n, y)? };
        // SAFETY: the caller's.
        unsafe { self.lora_add_picked(stream, m, x, y, n, record) }
    }

    /// The weight product of [`Part::product`], without its LoRA delta.
    ///
    /// # Safety
    ///
    /// `y` must address `n * m.n_out` f32 values on the stream's device.
    unsafe fn product_weight(
        &self,
        stream: &B::Stream,
        m: &Mat,
        n: u32,
        y: DevicePtr,
    ) -> Result<(), ModelError> {
        let w = self.w.mat(m);
        if m.layout == WeightLayout::Device {
            // SAFETY: the matrix is in the arena in its device layout and the
            // f16 activations were prepared for it.
            unsafe {
                self.kernels.product(
                    stream,
                    m.ty,
                    WeightLayout::Device,
                    self.opts.precision,
                    w,
                    self.at(self.s.act_h),
                    y,
                    m.n_in,
                    m.n_out,
                    n,
                )?;
            }
            return Ok(());
        }
        if self.fp4.get() {
            // SAFETY: the matrix is in the arena as the file stores it, the rows were prepared for
            // this product.
            unsafe {
                self.kernels.product_fp4(
                    stream,
                    w,
                    self.at(self.s.act_h),
                    y,
                    m.n_in,
                    m.n_out,
                    n,
                )?;
            }
        } else if self.batched.get() {
            for (first, rows, act) in self.act_ranges(true, m.n_in, n) {
                let at = y.offset(u64::from(first) * u64::from(m.n_out) * 4);
                // SAFETY: the activations were prepared for this path and the range is
                // inside the caller's rows.
                unsafe {
                    self.kernels.matvec(stream, m.ty, w, act, at, m.n_in, m.n_out, rows)?;
                }
            }
        } else {
            // SAFETY: the matrix is in the arena as the file stores it and the
            // activations were prepared for this path by `prepare`; what is lent is the
            // scratch's, and nothing reads it once they are.
            unsafe {
                match self.path(m, n)? {
                    None => self.kernels.matvec(
                        stream,
                        m.ty,
                        w,
                        self.at(self.s.act_q),
                        y,
                        m.n_in,
                        m.n_out,
                        n,
                    )?,
                    Some(path) => {
                        let act = match path {
                            PrefillPath::Int8 => self.s.act_q,
                            PrefillPath::F16 | PrefillPath::F16Flush => self.s.act_h,
                        };
                        self.kernels.matmul_lent(
                            stream,
                            m.ty,
                            path,
                            w,
                            self.at(act),
                            y,
                            m.n_in,
                            m.n_out,
                            n,
                            self.lent(m.n_in, n),
                        )?
                    }
                }
            }
        }
        Ok(())
    }

    /// What the scratch lends a product of `n` rows of `n_in` values: the end of the 8-bit
    /// form of the activations, behind their codes and scales. It holds their f32 copy, which
    /// only [`Part::prepare`] reads, before the products, and the decode kernel of a float
    /// matrix, whose group takes its rows in launches of their own and is lent nothing.
    fn lent(&self, n_in: u32, n: u32) -> Lent {
        let (act_q, status) = (self.at(self.s.act_q), self.at(self.s.status));
        Lent::behind(act_q, self.s.act_q_bytes, n_in, n, status)
    }

    /// Adds the LoRA delta of `m` to the product `y` from the plain f32 rows `x` (`n` rows).
    ///
    /// # Safety
    ///
    /// `x` must address `n * m.n_in` f32 values, `y` `n * m.n_out` f32 values, and the scratch
    /// must hold the low-rank temporary.
    pub(crate) unsafe fn lora_add(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        n: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's.
        unsafe { self.lora_add_rows(stream, m, x, y, n, 0) }
    }

    /// [`Part::lora_add`] for rows starting at `row_offset` of the group being enqueued (a
    /// chunk of a stream read); the step's rows of the group start at `self.row_base`.
    ///
    /// # Safety
    ///
    /// As [`Part::lora_add`].
    pub(crate) unsafe fn lora_add_rows(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        n: u32,
        row_offset: u32,
    ) -> Result<(), ModelError> {
        if m.lora == NO_LORA || n == 0 {
            return Ok(());
        }
        let Some((scales, count)) = self.lora_step.get() else {
            return Ok(());
        };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL {
            return Ok(());
        }
        let Some(group) = self.w.lora_groups.get(m.lora as usize) else {
            return Err(invalid("a LoRA group past the model's groups"));
        };
        let first_row = u64::from(self.row_base) + u64::from(row_offset);
        let scales = scales.offset(first_row * u64::from(count) * 4);
        let tmp = self.at(self.s.lora);
        for entry in &group.entries {
            if !self.lora_active.get(entry.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter matrices and the scratch are in the arena and sized for the
            // entry's shape; the scales address `n * count` f32 values from the group's first
            // row, with the adapter's at each row.
            unsafe {
                self.kernels.lora_rank(
                    stream,
                    x,
                    self.w.at(entry.a),
                    tmp,
                    n,
                    entry.n_in,
                    entry.rank,
                )?;
                self.kernels.lora_add(
                    stream,
                    tmp,
                    self.w.at(entry.b),
                    y,
                    scales.offset(u64::from(entry.adapter) * 4),
                    n,
                    entry.rank,
                    entry.n_out,
                    count,
                )?;
            }
        }
        Ok(())
    }

    /// [`Part::lora_add`] for the wanted rows of the output head: the scale of row `row` is
    /// that of record row `picked[row]` in the record's list of picked rows.
    ///
    /// # Safety
    ///
    /// As [`Part::lora_add`], with `record` addressing the full step record on the device.
    unsafe fn lora_add_picked(
        &self,
        stream: &B::Stream,
        m: &Mat,
        x: DevicePtr,
        y: DevicePtr,
        n: u32,
        record: DevicePtr,
    ) -> Result<(), ModelError> {
        if m.lora == NO_LORA || n == 0 {
            return Ok(());
        }
        let Some((scales, count)) = self.lora_step.get() else {
            return Ok(());
        };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL {
            return Ok(());
        }
        let Some(group) = self.w.lora_groups.get(m.lora as usize) else {
            return Err(invalid("a LoRA group past the model's groups"));
        };
        let tmp = self.at(self.s.lora);
        for entry in &group.entries {
            if !self.lora_active.get(entry.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter matrices and the scratch are in the arena and sized for the
            // entry's shape; `record` is the step's record whose picked rows name the scales.
            unsafe {
                self.kernels.lora_rank(
                    stream,
                    x,
                    self.w.at(entry.a),
                    tmp,
                    n,
                    entry.n_in,
                    entry.rank,
                )?;
                self.kernels.lora_add_picked(
                    stream,
                    record,
                    tmp,
                    self.w.at(entry.b),
                    y,
                    scales.offset(u64::from(entry.adapter) * 4),
                    n,
                    entry.rank,
                    entry.n_out,
                    count,
                    0,
                )?;
            }
        }
        Ok(())
    }

    /// The plain f32 rows of a half block's input (the normed residual stream, or the streams
    /// read of qwen4exp), at this group's rows.
    pub(crate) fn half_input(&self) -> DevicePtr {
        self.rows(self.s.xn, self.d)
    }

    /// The plain f32 rows of a core half's output (`width` values a row) before its output
    /// projection, at this group's rows.
    pub(crate) fn core_input(&self, width: u32) -> DevicePtr {
        self.rows(self.s.o, width)
    }

    /// Adds the embedding table's LoRA delta to the gathered rows at `x` from the step record
    /// at `record`.
    pub(crate) unsafe fn lora_embed(
        &self,
        stream: &B::Stream,
        record: DevicePtr,
        x: DevicePtr,
        rows: u32,
    ) -> Result<(), ModelError> {
        let Some((scales, count)) = self.lora_step.get() else { return Ok(()) };
        if count != self.w.lora_adapters {
            return Err(invalid(format!(
                "a step names {count} LoRA adapters and the model holds {}",
                self.w.lora_adapters
            )));
        }
        if scales == DevicePtr::NULL || self.w.lora_embed.is_empty() {
            return Ok(());
        }
        let scales = scales.offset(u64::from(self.row_base) * u64::from(count) * 4);
        for e in &self.w.lora_embed {
            if !self.lora_active.get(e.adapter as usize).copied().unwrap_or(false) {
                continue;
            }
            // SAFETY: the adapter table and the rows are on the device; `x` holds `rows` rows
            // of `d` values.
            unsafe {
                self.kernels.lora_embed_add(
                    stream,
                    record,
                    self.w.at(e.a),
                    self.w.at(e.b),
                    x,
                    scales.offset(u64::from(e.adapter) * 4),
                    rows,
                    e.rank,
                    self.d,
                    self.w.embedding.map_or(0, |e| e.table.n_vocab),
                    count,
                )?;
            }
        }
        Ok(())
    }

    /// `gate = silu(gate) * up` in place, as the f32 activation a LoRA delta on a down
    /// projection reads after the quantized/f16 form was prepared for the base product.
    pub(crate) unsafe fn hidden_f32(
        &self,
        stream: &B::Stream,
        gate: DevicePtr,
        up: DevicePtr,
        n: u32,
    ) -> Result<(), ModelError> {
        // SAFETY: the caller's buffers hold `n` f32 values.
        unsafe { Ok(self.kernels.hidden_f32(stream, Activation::PLAIN, Some(gate), up, gate, n)?) }
    }

    // --- exchange ----------------------------------------------------------------

    /// Adds the result `p` of a half block to the residual stream. (Under a
    /// tensor split `p` is a partial result and the merges of
    /// `Part::enqueue_tensor` do this.)
    pub(crate) fn merge(&mut self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let n = env.dims.n_rows;
        let (x, p) = (self.rows(self.s.x, self.d), self.rows(self.s.p, self.d));
        // SAFETY: `x` and `p` hold the step's rows of `d` values.
        unsafe { self.kernels.add_f32(env.stream, x, p, n * self.d)? };
        self.mark(env.stream, Phase::Layers)
    }

    /// Zeroes the partial result: this device holds nothing of the part of the
    /// block that is being summed.
    pub(crate) fn zero_partial(&self, env: &StepEnv<'_, B>) -> Result<(), ModelError> {
        let bytes = env.dims.n_rows as usize * self.d as usize * 4;
        // SAFETY: `p` holds the step's rows.
        unsafe { env.stream.fill(self.rows(self.s.p, self.d), 0, bytes)? };
        Ok(())
    }
}
