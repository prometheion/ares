//! The table a far pool of K and V is read through on a Vulkan device.
//!
//! The far pool holds the converted entries of the pages beyond VRAM in page-locked host memory
//! that the device reads and writes over its link (`ares_model`'s `blocks/far.rs`). The engine
//! locks it piece by piece as the sequences reach far pages, and gives pieces back when no page
//! in use lies in them. CUDA reads registered host memory at its host address, so a layer's far
//! slots there are one range of addresses and its kernels read slot `s` at `far + s * entry`.
//! Here each locked piece of each layer is an import of its own
//! ([`HostRegistration::mapped`](crate::HostRegistration::mapped)) at an address of its own, so
//! the kernels find a far slot through a table in VRAM, per layer: the slots of a piece (`u32`,
//! then four bytes of padding), then the address of each piece (`u64`, 0 while it is not
//! locked). `conv_slot` in `shaders/attn_common.glsl` reads it.
//!
//! The kernels take the table's address with bit 0 set as their `far_pool`
//! ([`FarTable::layer`]), which tells it from a copy of a layer's far slots in one range of
//! VRAM (the stage of a step on lent VRAM), which they take as it is. The engine changes the
//! table between steps, where it locks and unlocks the pieces ([`FarTable::publish`]); a step
//! names only pages in pieces that were locked before it was enqueued.

use std::sync::Mutex;

use crate::device::{Device, lock};
use crate::error::{Error, Result};
use crate::memory::{DeviceBuffer, DevicePtr};

/// The bytes before a layer's piece addresses: the slots of a piece and padding.
const HEADER: u64 = 8;

/// The tables of the far pool of one device part, one per layer, in one buffer of VRAM.
#[derive(Debug)]
pub struct FarTable {
    buffer: DeviceBuffer,
    layers: u32,
    pieces: u32,
    /// What the device's buffer is to hold: every layer's header and piece addresses, and
    /// whether it differs from what was written last.
    host: Mutex<(Vec<u64>, bool)>,
}

impl FarTable {
    /// The tables of `layers` layers whose far slots are cut into `pieces` pieces of
    /// `piece_slots` slots each, with no piece locked yet.
    pub fn new(device: &Device, layers: u32, pieces: u32, piece_slots: u32) -> Result<Self> {
        if layers == 0 || pieces == 0 || piece_slots == 0 {
            return Err(Error::invalid(
                "far pool",
                format!("{layers} layers of {pieces} pieces of {piece_slots} slots"),
            ));
        }
        let words = Self::stride_words(pieces) * layers as usize;
        let mut host = vec![0u64; words];
        for layer in 0..layers as usize {
            host[layer * Self::stride_words(pieces)] = u64::from(piece_slots);
        }
        let buffer = DeviceBuffer::new(device, (words * 8) as u64)?;
        let table = Self { buffer, layers, pieces, host: Mutex::new((host, true)) };
        table.publish()?;
        Ok(table)
    }

    /// The 64-bit words of one layer's table.
    fn stride_words(pieces: u32) -> usize {
        (HEADER / 8) as usize + pieces as usize
    }

    /// What the attention kernels take as the far pool of layer `layer`: the address of its
    /// table with bit 0 set.
    pub fn layer(&self, layer: u32) -> Result<DevicePtr> {
        self.check(layer, 0)?;
        let at = (layer as usize * Self::stride_words(self.pieces) * 8) as u64;
        Ok(DevicePtr::from_raw(self.buffer.ptr().offset(at).as_raw() | 1))
    }

    /// Piece `piece` of layer `layer` lies at `at` on the device (`None`: it is not locked any
    /// more). The device sees it after [`FarTable::publish`].
    pub fn set(&self, layer: u32, piece: u32, at: Option<DevicePtr>) -> Result<()> {
        self.check(layer, piece)?;
        let word = layer as usize * Self::stride_words(self.pieces) + 1 + piece as usize;
        let value = at.map_or(0, DevicePtr::as_raw);
        let mut host = lock(&self.host);
        if host.0[word] != value {
            host.0[word] = value;
            host.1 = true;
        }
        Ok(())
    }

    /// Writes what changed since the last call into the device's tables, and returns when it is
    /// there: a step enqueued after this reads the pieces as they are now. Steps already
    /// submitted name no piece whose address changes (a piece is set when it is locked, before
    /// any step names its pages, and cleared once no page in use lies in it).
    pub fn publish(&self) -> Result<()> {
        let mut host = lock(&self.host);
        if !host.1 {
            return Ok(());
        }
        let bytes: Vec<u8> = host.0.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.buffer.write(0, &bytes)?;
        host.1 = false;
        Ok(())
    }

    fn check(&self, layer: u32, piece: u32) -> Result<()> {
        if layer >= self.layers || piece >= self.pieces {
            return Err(Error::invalid(
                "far pool",
                format!(
                    "piece {piece} of layer {layer} of a table of {} layers of {} pieces",
                    self.layers, self.pieces
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layers_table_is_its_header_then_one_address_per_piece() {
        assert_eq!(FarTable::stride_words(1), 2);
        assert_eq!(FarTable::stride_words(39), 40);
    }
}
