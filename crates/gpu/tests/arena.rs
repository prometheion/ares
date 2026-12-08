//! An arena in buffers no larger than a limit ([`ares_gpu::Arena`], #257), on CUDA and on Vulkan:
//! cut where tensors begin, every offset's address in its buffer, and writes and reads across a
//! cut. The device's own limit is far above these sizes, so the test sets a small one.
//!
//! ```sh
//! ARES_TEST_VULKAN=1 ARES_TEST_CUDA=1 cargo test -p ares-gpu --test arena -- --test-threads=1
//! ```

use ares_gpu::{Arena, Cuda, Gpu, Vulkan};

fn arena_on<B: Gpu>(device: &B::Device) {
    let starts = [0u64, 4096, 12288, 65536, 69632, 131072];
    let len = 190_000u64;
    let arena = Arena::<B>::with_limit(device, len, &starts, 65536).unwrap();
    assert_eq!(arena.buffers(), 3, "cut at 65536 and 131072");
    assert_eq!(arena.len(), len);
    // A tensor's whole range lies in one buffer; a range across a cut is refused as a slice.
    assert!(arena.slice(4096, 8192).is_ok());
    assert!(arena.slice(65000, 1000).is_err());
    assert_eq!(arena.ptr(70000).as_raw() - arena.ptr(65536).as_raw(), 70000 - 65536);
    let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    arena.write(0, &data).unwrap();
    let mut back = vec![0u8; len as usize];
    arena.read(0, &mut back).unwrap();
    assert_eq!(back, data);
    let mut part = vec![0u8; 1000];
    arena.read(65000, &mut part).unwrap();
    assert_eq!(part, data[65000..66000]);
    assert!(arena.write(len - 10, &[0; 11]).is_err());
    let error = Arena::<B>::with_limit(device, len, &[0, 100], 65536).unwrap_err().to_string();
    assert!(error.contains("largest buffer"), "{error}");
}

#[test]
fn an_arena_is_cut_into_buffers_under_the_limit_on_both_backends() {
    if std::env::var_os("ARES_TEST_CUDA").is_some() {
        let cuda = ares_cuda::Device::open(0, ares_cuda::Wait::Block).unwrap();
        arena_on::<Cuda>(&cuda);
    }
    if std::env::var_os("ARES_TEST_VULKAN").is_some() {
        let ordinals = ares_vulkan::test_devices().expect("the Vulkan loader");
        for ordinal in ordinals {
            let vulkan = ares_vulkan::Device::open(ordinal).unwrap();
            arena_on::<Vulkan>(&vulkan);
        }
    }
}
