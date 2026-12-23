//! The DFlash drafter's kernels on Vulkan, forwarded to `ares-vulkan`'s twins with the plain
//! data converted: the ring and selector shapes are `ares-cuda`'s, converted into the Vulkan
//! layer's twins, and every address goes through [`vk`].

use super::{Vulkan, vk};
use crate::{DevicePtr, Ring, Selector};
use ares_vulkan::Stream;

fn vk_ring(ring: &Ring) -> ares_vulkan::Ring {
    ares_vulkan::Ring { ptr: vk(ring.ptr), layers: ring.layers, cells: ring.cells, kv: ring.kv }
}

fn vk_selector(selector: &Selector) -> ares_vulkan::Selector {
    ares_vulkan::Selector {
        successor: vk(selector.successor),
        predecessor: vk(selector.predecessor),
        ty: selector.ty,
        row_bytes: selector.row_bytes,
        rank: selector.rank,
        top_k: selector.top_k,
    }
}

#[allow(clippy::too_many_arguments)]
impl crate::DflashKernels<Vulkan> for ares_vulkan::DflashKernels {
    fn load(device: &ares_vulkan::Device) -> crate::Result<Self> {
        Ok(ares_vulkan::DflashKernels::load(device)?)
    }

    /// `dflash_top.comp` takes a row in one stage.
    fn top_scratch_bytes(_rows: u32, _n: u32, _k: u32) -> u64 {
        0
    }

    /// `dflash_attend.comp` reads the whole window in one stage.
    fn attend_scratch_bytes(_sequences: u32, _heads: u32, _block: u32, _window: u32) -> u64 {
        0
    }

    unsafe fn tap(
        &self,
        stream: &Stream,
        src: DevicePtr,
        n: u32,
        stream_pitch: u64,
        row_pitch: u32,
        dst: DevicePtr,
        dst_pitch: u32,
        d: u32,
        rows: u32,
    ) -> crate::Result<()> {
        // SAFETY: the caller keeps the contract of `ares_vulkan::DflashKernels::tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::tap(
                self,
                stream,
                vk(src),
                n,
                stream_pitch,
                row_pitch,
                vk(dst),
                dst_pitch,
                d,
                rows,
            )
        }?)
    }

    unsafe fn conv(
        &self,
        stream: &Stream,
        x: DevicePtr,
        dynamic: DevicePtr,
        base: DevicePtr,
        y: DevicePtr,
        d: u32,
        group: u32,
        kernel: u32,
        side: u32,
        block: u32,
        rows: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::conv(
                self,
                stream,
                vk(x),
                vk(dynamic),
                vk(base),
                vk(y),
                d,
                group,
                kernel,
                side,
                block,
                rows,
            )
        }?)
    }

    unsafe fn head_norm_rope(
        &self,
        stream: &Stream,
        x: DevicePtr,
        norm: Option<DevicePtr>,
        heads: u32,
        dim: u32,
        positions: DevicePtr,
        base: f32,
        eps: f32,
        rows: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::head_norm_rope(
                self,
                stream,
                vk(x),
                norm.map(vk),
                heads,
                dim,
                vk(positions),
                base,
                eps,
                rows,
            )
        }?)
    }

    unsafe fn ring_write(
        &self,
        stream: &Stream,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        slots: DevicePtr,
        positions: DevicePtr,
        layer: u32,
        rows: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::ring_write(
                self,
                stream,
                vk(k),
                vk(v),
                &vk_ring(ring),
                vk(slots),
                vk(positions),
                layer,
                rows,
            )
        }?)
    }

    unsafe fn attend(
        &self,
        stream: &Stream,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        ring: &Ring,
        out: DevicePtr,
        seqs: DevicePtr,
        _scratch: DevicePtr,
        layer: u32,
        window: u32,
        block: u32,
        causal: bool,
        heads: u32,
        kv_heads: u32,
        sequences: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::attend(
                self,
                stream,
                vk(q),
                vk(k),
                vk(v),
                &vk_ring(ring),
                vk(out),
                vk(seqs),
                layer,
                window,
                block,
                causal,
                heads,
                kv_heads,
                sequences,
            )
        }?)
    }

    unsafe fn swiglu(
        &self,
        stream: &Stream,
        gate: DevicePtr,
        up: DevicePtr,
        out: DevicePtr,
        n: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::swiglu(self, stream, vk(gate), vk(up), vk(out), n)
        }?)
    }

    unsafe fn top(
        &self,
        stream: &Stream,
        logits: DevicePtr,
        n: u32,
        stride: u32,
        k: u32,
        cols: DevicePtr,
        vals: DevicePtr,
        _scratch: DevicePtr,
        rows: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::top(
                self,
                stream,
                vk(logits),
                n,
                stride,
                k,
                vk(cols),
                vk(vals),
                rows,
            )
        }?)
    }

    unsafe fn select(
        &self,
        stream: &Stream,
        cols: DevicePtr,
        vals: DevicePtr,
        gate: DevicePtr,
        head_tokens: DevicePtr,
        selector: &Selector,
        positions: u32,
        seqs: DevicePtr,
        lattice: DevicePtr,
        record_tokens: DevicePtr,
        drafts: DevicePtr,
        probs: DevicePtr,
        sequences: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::select(
                self,
                stream,
                vk(cols),
                vk(vals),
                vk(gate),
                vk(head_tokens),
                &vk_selector(selector),
                positions,
                vk(seqs),
                vk(lattice),
                vk(record_tokens),
                vk(drafts),
                vk(probs),
                sequences,
            )
        }?)
    }

    unsafe fn tree(
        &self,
        stream: &Stream,
        vals: DevicePtr,
        lattice: DevicePtr,
        seqs: DevicePtr,
        k: u32,
        positions: u32,
        tree: DevicePtr,
        sequences: u32,
    ) -> crate::Result<()> {
        // SAFETY: as in `tap`.
        Ok(unsafe {
            ares_vulkan::DflashKernels::tree(
                self,
                stream,
                vk(vals),
                vk(lattice),
                vk(seqs),
                k,
                positions,
                vk(tree),
                sequences,
            )
        }?)
    }
}
