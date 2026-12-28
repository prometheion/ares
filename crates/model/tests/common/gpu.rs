//! What the tests that open GPUs share: the devices they open, only with
//! `ARES_TEST_CUDA` set and only one test at a time, and the copies of values
//! to and from a device.

use std::cell::RefCell;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use ares_cuda::{Device, DeviceBuffer, Wait, device_count};

/// The cards, which one test of a binary has at a time.
///
/// A test binary runs its tests on several threads unless it is told
/// otherwise, and tests that use the cards at once get in each other's way:
/// they share the driver's primary context of each device, the process's gate
/// of page-locked memory (`ares_cuda::gate`), and the VRAM each of them sizes
/// its model by, and an engine that one test left working takes the devices
/// from the next. So every test that opens a GPU holds this lock: [`enabled`]
/// takes it, and every function here that opens devices calls that. It is
/// held until the test's thread ends, which is after the test has dropped
/// its engines, sessions and devices, also when it fails. A test is the
/// thread the test harness runs it on: a thread the test starts itself must
/// not call these functions.
static CARDS: Mutex<()> = Mutex::new(());

thread_local! {
    /// The lock of the cards, held by the test that runs on this thread.
    static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
}

/// Waits until no other test of the binary has the cards, and holds them for
/// the test on this thread until it ends. A test that failed while it held
/// them gave them up all the same.
fn hold_the_cards() {
    HELD.with_borrow_mut(|held| {
        if held.is_none() {
            *held = Some(CARDS.lock().unwrap_or_else(PoisonError::into_inner));
        }
    });
}

/// Whether the tests that open GPUs run: `ARES_TEST_CUDA` is set. Says so when
/// they do not. When they do, the test on this thread has the cards until it
/// ends (see [`CARDS`]). Four switches of the server hold for them too: with
/// `ARES_TEST_SPLIT_EXPERTS` the steps of a mixture are split at the experts, as on AMD's cards,
/// with `ARES_TEST_HIP_AHEAD` such steps run ahead of the host where they can, with
/// `ARES_TEST_HIP_SIDE_STREAMS` they copy their records on a stream beside theirs, and with
/// `ARES_TEST_READ_IN_RAM=always` the cards read the experts of the RAM tier where they lie.
pub fn enabled() -> bool {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped on CUDA: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return false;
    }
    if std::env::var_os("ARES_TEST_SPLIT_EXPERTS").is_some() {
        ares_gpu::split_at_experts();
    }
    if std::env::var_os("ARES_TEST_HIP_AHEAD").is_some() {
        ares_gpu::run_split_steps_ahead();
    }
    if std::env::var_os("ARES_TEST_HIP_SIDE_STREAMS").is_some() {
        ares_gpu::copy_beside_split_steps();
    }
    if std::env::var_os("ARES_TEST_READ_IN_RAM").is_some_and(|way| way == "always") {
        ares_model::mixture::insist_on_in_ram(ares_model::mixture::InRam::Always);
    }
    hold_the_cards();
    true
}

/// Whether the tests that open Vulkan devices run: `ARES_TEST_VULKAN` is set. When they do,
/// the test on this thread has the cards until it ends (see [`CARDS`]).
pub fn vulkan_enabled() -> bool {
    if std::env::var_os("ARES_TEST_VULKAN").is_none() {
        return false;
    }
    hold_the_cards();
    true
}

/// The Vulkan device of the tests, opened once for all the tests of a file: the one
/// `ARES_TEST_DEVICE` names among those the switches of `ares_vulkan::test_devices` leave
/// (`ARES_TEST_VULKAN_DEVICE`, `_SUBGROUP`, `_PLAIN`), the first by default; `None` without
/// `ARES_TEST_VULKAN` or when the switches leave none. Like CUDA's devices, it is never
/// closed: the driver has crashed when a device was destroyed at exit
/// (`docs/dev/architecture/vulkan.md`).
pub fn vulkan() -> Option<&'static ares_vulkan::Device> {
    static DEVICE: OnceLock<Option<ares_vulkan::Device>> = OnceLock::new();
    if !vulkan_enabled() {
        return None;
    }
    DEVICE
        .get_or_init(|| {
            let at: usize =
                std::env::var("ARES_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let device = vulkan_devices().get(at).cloned();
            if device.is_none() {
                eprintln!("skipped: the Vulkan test switches leave no device {at}");
            }
            device
        })
        .as_ref()
}

/// The Vulkan devices `ARES_TEST_DEVICES` names (a list of their places among those the
/// switches of `ares_vulkan::test_devices` leave, `0` by default), each opened once for the
/// tests of a file; `None` without `ARES_TEST_VULKAN`.
pub fn vulkan_list() -> Option<Vec<ares_vulkan::Device>> {
    if !vulkan_enabled() {
        return None;
    }
    let wanted = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0".into());
    let all = vulkan_devices();
    let list = wanted.split(',').map(|d| {
        let at: usize = d.trim().parse().expect("ARES_TEST_DEVICES: a list of numbers");
        assert!(at < all.len(), "Vulkan device {at} of {}", all.len());
        all[at].clone()
    });
    Some(list.collect())
}

/// The device `ARES_TEST_DEVICE` names (0 by default), opened once for all the
/// tests of a file.
pub fn gpu() -> Option<&'static Device> {
    static DEVICE: OnceLock<Device> = OnceLock::new();
    if !enabled() {
        return None;
    }
    Some(DEVICE.get_or_init(|| {
        let ordinal =
            std::env::var("ARES_TEST_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        Device::open(ordinal, Wait::Block).expect("open device")
    }))
}

/// Every device of the machine, opened once for all the tests of a file.
pub fn gpus() -> Option<&'static [Device]> {
    static DEVICES: OnceLock<Vec<Device>> = OnceLock::new();
    if !enabled() {
        return None;
    }
    Some(DEVICES.get_or_init(|| {
        let count = device_count().expect("the CUDA driver");
        assert!(count > 0, "ARES_TEST_CUDA is set but the driver reports no device");
        (0..count).map(|i| Device::open(i, Wait::Block).expect("open device")).collect()
    }))
}

/// The devices `ARES_TEST_DEVICES` names (a list of numbers, `0` by default),
/// opened for one test, with waits that spin.
pub fn devices() -> Option<Vec<Device>> {
    if !enabled() {
        return None;
    }
    let wanted = std::env::var("ARES_TEST_DEVICES").unwrap_or_else(|_| "0".into());
    let count = device_count().expect("the CUDA driver");
    Some(
        wanted
            .split(',')
            .map(|d| {
                let ordinal: u32 = d.trim().parse().expect("ARES_TEST_DEVICES: a list of numbers");
                assert!(ordinal < count, "device {ordinal} of {count}");
                Device::open(ordinal, Wait::Spin).expect("open device")
            })
            .collect(),
    )
}

/// `values` in a new buffer on `device`.
pub fn upload(device: &Device, values: &[f32]) -> DeviceBuffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = DeviceBuffer::new(device, bytes.len().max(64) as u64).unwrap();
    buffer.write(0, &bytes).unwrap();
    buffer
}

/// The first `bytes` bytes of `buffer`.
pub fn download(buffer: &DeviceBuffer, bytes: u64) -> Vec<u8> {
    let mut raw = vec![0u8; bytes as usize];
    buffer.read(0, &mut raw).unwrap();
    raw
}

/// A device of the tests on either backend: how many there are, one opened by its ordinal
/// among them, and whether the backend has the tensor split (both have the split by layers).
pub trait TestDevice: ares_gpu::GpuDevice<Gpu: ares_runtime::Backend> {
    /// Whether a dense model takes a tensor split on this backend (CUDA; not built on Vulkan,
    /// whose devices split by layers).
    const TENSOR_SPLIT: bool;
    /// The devices the tests can open.
    fn count() -> u32;
    /// Device `ordinal` of [`TestDevice::count`].
    fn open(ordinal: u32) -> Self;
}

impl TestDevice for Device {
    const TENSOR_SPLIT: bool = true;

    fn count() -> u32 {
        device_count().expect("the CUDA driver")
    }

    fn open(ordinal: u32) -> Self {
        Device::open(ordinal, Wait::Block).expect("open device")
    }
}

/// Ends the process at once when it exits, with its status: the NVIDIA driver crashes in its exit
/// handlers after many pipelines ("double free or corruption", after every test had passed; see
/// `tests/layers_vulkan.rs`).
extern "C" fn leave(status: i32, _: *mut std::ffi::c_void) {
    unsafe extern "C" {
        fn _exit(status: i32) -> !;
    }
    // SAFETY: `_exit` takes any status and does not return.
    unsafe { _exit(status) }
}

/// Registers [`leave`] for the exit of the process.
fn leave_at_exit() {
    unsafe extern "C" {
        fn on_exit(
            callback: extern "C" fn(i32, *mut std::ffi::c_void),
            arg: *mut std::ffi::c_void,
        ) -> i32;
    }
    // SAFETY: registering a function that ends the process; it uses no argument.
    unsafe { on_exit(leave, std::ptr::null_mut()) };
}

/// The Vulkan devices the switches leave, each opened once for the tests of a file (a Vulkan
/// device is never closed, see [`vulkan`]).
fn vulkan_devices() -> &'static [ares_vulkan::Device] {
    static DEVICES: OnceLock<Vec<ares_vulkan::Device>> = OnceLock::new();
    DEVICES.get_or_init(|| {
        let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
        let opened = ordinals
            .iter()
            .map(|o| ares_vulkan::Device::open(*o).expect("open the Vulkan device"))
            .collect();
        leave_at_exit();
        opened
    })
}

impl TestDevice for ares_vulkan::Device {
    const TENSOR_SPLIT: bool = false;

    fn count() -> u32 {
        vulkan_devices().len() as u32
    }

    fn open(ordinal: u32) -> Self {
        vulkan_devices()[ordinal as usize].clone()
    }
}
