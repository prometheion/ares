//! A kernel that fails with an error the driver keeps for good (an illegal address) takes the
//! devices from the process: the driver refuses a context of any device to it from then on, also
//! once every handle of the failed context is gone (#236: the 35B failed so, and the server could
//! not load the model again). The crate says so ([`ares_cuda::devices_lost`]), and an open says
//! why instead of the driver's code, so that the server restarts in place.
//!
//! A test binary of its own: the fault takes the devices from every other test of the process. It
//! runs only with `ARES_TEST_CUDA=1`, on device 0.

// The launch reads and writes an address that is not mapped, on purpose.
#![allow(clippy::undocumented_unsafe_blocks)]

use ares_cuda::{
    Device, DeviceBuffer, DevicePtr, Error, IndexerShape, Module, Q4Kernels, SelectionRule, Stream,
    Wait,
};

#[test]
fn an_illegal_address_takes_the_devices_from_the_process_and_an_open_says_so() {
    if std::env::var_os("ARES_TEST_CUDA").is_none() {
        eprintln!("skipped: set ARES_TEST_CUDA=1 to run the tests that open GPUs");
        return;
    }
    let shape = IndexerShape { n_head: 4, key_dim: 128, block: 4, top_k: 2048, rope_dim: 64 };
    let device = Device::open(0, Wait::Block).unwrap();
    // A module loaded before the fault: asking it for a kernel after the fault reaches the
    // driver with the spoiled context, whose error is the driver's and not a missing function.
    let ptx = b".version 8.0\n.target sm_75\n.address_size 64\n.visible .entry k() { ret; }\n\0";
    let module = Module::load(&device, ptx).unwrap();
    module.function("k").unwrap();
    {
        let stream = Stream::new(&device, 0).unwrap();
        let q4 = Q4Kernels::load(&device).unwrap();
        let kept = DeviceBuffer::new(&device, 1 << 20).unwrap();
        // A row record far outside anything mapped.
        let nowhere = DevicePtr::NULL.offset(1 << 46);
        unsafe {
            q4.select(
                &stream,
                shape,
                SelectionRule::CellBudget,
                nowhere,
                nowhere,
                None,
                nowhere,
                nowhere,
                0,
                1,
                1,
                shape.max_ranges(0),
            )
            .unwrap();
        }
        let failed = stream.synchronize().unwrap_err().to_string();
        assert!(failed.contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{failed}");
        // The context is spoiled for every call now.
        assert!(DeviceBuffer::new(&device, 4096).and_then(|b| b.write(0, &[1; 16])).is_err());
        drop(kept);
    }
    drop(device);

    let lost = ares_cuda::devices_lost().expect("the crate knows the devices are lost");
    assert!(lost.contains("CUDA_ERROR_ILLEGAL_ADDRESS"), "{lost}");
    for ordinal in 0..ares_cuda::device_count().unwrap() {
        match Device::open(ordinal, Wait::Block) {
            Err(Error::DevicesLost(why)) => assert_eq!(why, lost),
            other => panic!("device {ordinal} opened after the fault: {other:?}"),
        }
    }
    let error = module.function("k").unwrap_err();
    assert!(!matches!(error, Error::NoSuchKernel(_)), "{error}");
}
