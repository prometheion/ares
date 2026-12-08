//! What the tests of this crate share: the devices they open and the copies of values to and
//! from a device; the generator and the weight blocks of every type ([`blocks`]) are the ones
//! both backends' tests use (`ares-testing`). The benches (`examples/`) include it too, for
//! the generator and the copies.

// Each test crate uses what it needs of this module.
#![allow(dead_code, unused_imports)]

pub use ares_testing::{Rng, blocks};

use std::sync::OnceLock;

use ares_cuda::{Device, DeviceBuffer, Wait, device_count};

/// Every device of the machine, opened once for all the tests of a file. `None`, and a line
/// that says so, unless `ARES_TEST_CUDA` is set: opening a device takes a few hundred MiB of
/// its memory, which is not to be taken next to a model that fills the cards.
pub fn gpus() -> Option<&'static [Device]> {
    static DEVICES: OnceLock<Option<Vec<Device>>> = OnceLock::new();
    DEVICES
        .get_or_init(|| {
            if std::env::var_os("ARES_TEST_CUDA").is_none() {
                eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
                return None;
            }
            let count = device_count().expect("the CUDA driver");
            assert!(count > 0, "ARES_TEST_CUDA is set but the driver reports no device");
            Some((0..count).map(|i| Device::open(i, Wait::Block).expect("open device")).collect())
        })
        .as_deref()
}

/// The bytes of f32 values.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The bytes of u32 values.
pub fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The f32 values of bytes.
pub fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The first `len` bytes of a device buffer.
pub fn download(buffer: &DeviceBuffer, len: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    buffer.read(0, &mut bytes).unwrap();
    bytes
}

/// The first `n` f32 values of a device buffer.
pub fn read_f32(buffer: &DeviceBuffer, n: usize) -> Vec<f32> {
    bytes_f32(&download(buffer, n * 4))
}

/// A device buffer that holds `bytes` (at least 16 bytes, for an empty list).
pub fn upload(device: &Device, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::new(device, (bytes.len() as u64).max(16)).unwrap();
    if !bytes.is_empty() {
        buffer.write(0, bytes).unwrap();
    }
    buffer
}

/// A device buffer that holds `values` (at least 16 bytes, for an empty list).
pub fn upload_f32(device: &Device, values: &[f32]) -> DeviceBuffer {
    upload(device, &f32_bytes(values))
}

/// Largest absolute difference, relative to the largest value of `reference`; infinite when a
/// value of `got` is not finite (`f64::max` would pass over a NaN).
pub fn rel_max(got: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(got.len(), reference.len());
    if got.iter().any(|g| !g.is_finite()) {
        return f64::INFINITY;
    }
    let scale = reference.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    got.iter().zip(reference).fold(0.0f64, |m, (g, r)| m.max((f64::from(*g) - r).abs())) / scale
}
