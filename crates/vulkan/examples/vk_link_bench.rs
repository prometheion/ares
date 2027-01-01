//! Measures how fast two Vulkan devices exchange data through host pages and a shared
//! semaphore, per message size: the hand-over of a layer split's lane, with the sizes of the CUDA
//! layer's `linkbench`, so the numbers can be put next to `docs/dev/architecture/devices.md`'s
//! table. The cost of a small message (latency) and of a large one (bandwidth) decides how a
//! model is split. It opens both devices, so run it only when their memory is free:
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_link_bench
//! ```

use std::sync::Arc;
use std::time::Instant;

use ares_vulkan::{
    Device, DeviceBuffer, HostPages, Mesh, Result, SharedTimeline, Stream, Wait, device_count,
    devices,
};

const SIZES: &[usize] = &[4 << 10, 40 << 10, 256 << 10, 1 << 20, 8 << 20, 64 << 20];

fn main() -> Result<()> {
    for info in devices()? {
        println!(
            "Vulkan{}: {} ({} MiB{})",
            info.ordinal,
            info.name,
            info.total_memory >> 20,
            info.pci.map_or(String::new(), |p| format!(", PCI {p}")),
        );
    }
    if device_count()? < 2 {
        println!("one device: nothing to measure");
        return Ok(());
    }
    let a = Device::open_with(0, Wait::Spin)?;
    let b = Device::open_with(1, Wait::Spin)?;
    let pair = [a.clone(), b.clone()];

    let made = Instant::now();
    let mesh = Mesh::new(&pair)?;
    println!("\nthe mesh takes the {:?} route (made in {:?})", mesh.route(), made.elapsed());
    for (route, why) in mesh.rejected() {
        println!("  not {route:?}: {why}");
    }
    drop(mesh);

    println!("\n{:<44} {:>9} {:>12} {:>10}", "route", "size", "median", "rate");
    println!("(no peer copy between the devices exists in Vulkan on this driver)");
    for (src, dst) in [(&a, &b), (&b, &a)] {
        copy_via_host_pages(src, dst)?;
    }
    Ok(())
}

/// Device to shared host pages on the source's stream, then host pages to device on the
/// destination's stream, which waits on a timeline semaphore the source's stream sets: the
/// two copies and the hand-over of the mesh's host route.
fn copy_via_host_pages(src_device: &Device, dst_device: &Device) -> Result<()> {
    let max = *SIZES.last().expect("sizes");
    let src = DeviceBuffer::new(src_device, max as u64)?;
    let dst = DeviceBuffer::new(dst_device, max as u64)?;
    let pages = Arc::new(HostPages::new(&[src_device, dst_device], max)?);
    let src_view = DeviceBuffer::import_host(src_device, &pages)?;
    let dst_view = DeviceBuffer::import_host(dst_device, &pages)?;
    let timeline = SharedTimeline::new(&[src_device.clone(), dst_device.clone()])?;
    let src_stream = Stream::new(src_device)?;
    let dst_stream = Stream::new(dst_device)?;
    src_stream.link(&dst_stream);
    // SAFETY: the whole source buffer, alive for the function.
    unsafe { src_stream.fill(src.ptr(), 0x5a, max)? };
    src_stream.synchronize()?;

    let label = format!(
        "host pages + semaphore Vulkan{} -> Vulkan{}",
        src_device.ordinal(),
        dst_device.ordinal()
    );
    let mut value = 0u64;
    for &size in SIZES {
        let reps = if size <= 1 << 20 { 200 } else { 20 };
        let mut times = Vec::with_capacity(reps);
        for _ in 0..reps + 5 {
            value += 1;
            let start = Instant::now();
            // SAFETY: `size` bytes within buffers of `max` bytes on the named devices; the
            // pages are untouched until the destination's stream has finished.
            unsafe {
                src_stream.copy(src_view.ptr(), src.ptr(), size)?;
                timeline.signal(&src_stream, value)?;
                timeline.wait(&dst_stream, value)?;
                dst_stream.copy(dst.ptr(), dst_view.ptr(), size)?;
            }
            dst_stream.synchronize()?;
            times.push(start.elapsed().as_secs_f64());
        }
        // The first runs include one-time setup.
        let mut times = times.split_off(5);
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!(
            "{label:<44} {:>7} K {:>9.1} us {:>7.2} GB/s",
            size >> 10,
            median * 1e6,
            size as f64 / median / 1e9
        );
    }
    Ok(())
}
