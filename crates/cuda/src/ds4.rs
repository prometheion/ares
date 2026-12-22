//! The DeepSeek-V4.1 kernels of `kernels/ds4.cu`: the embedding streams, the
//! initial hyper-connection state, the mix and split of the hyper-connections,
//! their pre-norm and their post step.

use crate::device::Device;
use crate::error::Result;
use crate::memory::DevicePtr;
use crate::module::{Args, Function, Module};
use crate::stream::Stream;

/// The module `build.rs` compiled from `kernels/ds4.cu`.
static IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ds4.fatbin"));

const THREADS: u32 = 256;
const HC_PRE_THREADS: u32 = 1024;

/// The DeepSeek-V4.1 kernels on one device.
#[derive(Clone, Debug)]
pub struct DeepSeek41Kernels {
    embed_streams: Function,
    init_pre: Function,
    hc_mix: Function,
    hc_split: Function,
    hc_pre_norm: Function,
    hc_post: Function,
}

impl DeepSeek41Kernels {
    pub fn load(device: &Device) -> Result<Self> {
        let module = Module::load(device, IMAGE)?;
        Ok(Self {
            embed_streams: module.function("ares_ds4_embed_streams")?,
            init_pre: module.function("ares_ds4_init_pre")?,
            hc_mix: module.function("ares_ds4_hc_mix")?,
            hc_split: module.function("ares_ds4_hc_split")?,
            hc_pre_norm: module.function("ares_ds4_hc_pre_norm")?,
            hc_post: module.function("ares_ds4_hc_post")?,
        })
    }

    /// Writes each embedding row rounded to bf16 into `hc` equal streams.
    ///
    /// # Safety
    ///
    /// `row` holds `rows * dim` f32 values and `h` holds `rows * hc * dim`
    /// f32 values on the stream's device.
    pub unsafe fn embed_streams(
        &self,
        stream: &Stream,
        row: DevicePtr,
        h: DevicePtr,
        rows: u32,
        dim: u32,
        hc: u32,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(row).ptr(h).u32(rows).u32(dim).u32(hc);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.embed_streams.launch(stream, [rows, 1, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Initialises the first hyper-connection `pre` of each row to stream 0.
    ///
    /// # Safety
    ///
    /// `pre` holds `rows * 8` f32 values on the stream's device.
    pub unsafe fn init_pre(
        &self,
        stream: &Stream,
        pre: DevicePtr,
        rows: u32,
        hc: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new().ptr(pre).u32(rows).u32(hc);
        // SAFETY: the arguments match the kernel; the range is the caller's.
        unsafe { self.init_pre.launch(stream, [rows, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Computes the `n_mix` hyper-connection mixes of each row:
    /// `mixes[row * 32 + m] = (h · fn[m]) / rms(h)`.
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hcdim` f32 values, `fn` `n_mix * hcdim`, `mixes`
    /// `rows * 32`; `n_mix` is at most 32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_mix(
        &self,
        stream: &Stream,
        h: DevicePtr,
        fn_ptr: DevicePtr,
        hcdim: u32,
        n_mix: u32,
        rows: u32,
        eps: f32,
        mixes: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || n_mix == 0 || hcdim == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(h).ptr(fn_ptr).u32(hcdim).u32(n_mix).u32(rows).f32(eps).ptr(mixes);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_mix.launch(stream, [n_mix, rows, 1], [THREADS, 1, 1], 0, args) }
    }

    /// Splits the mixes of each row into `pre` (stride 8), `post` (stride 8)
    /// and `comb` (stride 64) with the reference sinkhorn normalisation.
    ///
    /// # Safety
    ///
    /// `mixes` holds `rows * 32` f32 values, `scale` 3 and `base` 32 f32
    /// values, `pre`/`post` `rows * 8`, and `comb` `rows * 64`; `hc` is in
    /// `1..=8`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_split(
        &self,
        stream: &Stream,
        mixes: DevicePtr,
        scale: DevicePtr,
        base: DevicePtr,
        hc: u32,
        iters: u32,
        eps: f32,
        rows: u32,
        pre: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let args = Args::new()
            .ptr(mixes)
            .ptr(scale)
            .ptr(base)
            .u32(hc)
            .u32(iters)
            .f32(eps)
            .u32(rows)
            .ptr(pre)
            .ptr(post)
            .ptr(comb);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_split.launch(stream, [rows, 1, 1], [32, 1, 1], 0, args) }
    }

    /// Mixes the `hc` streams of each row with `mix` and applies the RMS norm
    /// with `weight`, or a plain RMS norm when `weight` is null.
    ///
    /// # Safety
    ///
    /// `h` holds `rows * hc * dim` f32 values, `mix` `rows * 32`, `weight`
    /// `dim` or null, and `x` `rows * dim`; `dim` is at most `8 * 1024`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_pre_norm(
        &self,
        stream: &Stream,
        h: DevicePtr,
        mix: DevicePtr,
        weight: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        eps: f32,
        x: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(h).ptr(mix).ptr(weight).u32(dim).u32(hc).u32(rows).f32(eps).ptr(x);
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_pre_norm.launch(stream, [rows, 1, 1], [HC_PRE_THREADS, 1, 1], 0, args) }
    }

    /// Applies the hyper-connection post step of each row, in place when
    /// `out` equals `res`.
    ///
    /// # Safety
    ///
    /// `y` holds `rows * dim` f32 values, `res` `rows * hc * dim`, `post`
    /// `rows * 8`, `comb` `rows * 64`, and `out` `rows * hc * dim`; overlap is
    /// allowed only between `out` and `res`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_post(
        &self,
        stream: &Stream,
        y: DevicePtr,
        res: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        dim: u32,
        hc: u32,
        rows: u32,
        out: DevicePtr,
    ) -> Result<()> {
        if rows == 0 || dim == 0 || hc == 0 {
            return Ok(());
        }
        let args =
            Args::new().ptr(y).ptr(res).ptr(post).ptr(comb).u32(dim).u32(hc).u32(rows).ptr(out);
        let grid = [dim.div_ceil(THREADS), rows, 1];
        // SAFETY: the arguments match the kernel; the ranges are the caller's.
        unsafe { self.hc_post.launch(stream, grid, [THREADS, 1, 1], 0, args) }
    }
}
