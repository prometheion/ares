//! Where the memory of a Vulkan device went: the heaps and memory types its driver describes,
//! a line for every large allocation, and after the load what the driver's budget and the
//! kernel count of this process per heap and region, with a warning by name where memory the
//! engine allocated for the device lives in system memory.
//!
//! A device-local memory type is no promise of video memory: on amdgpu with RADV a buffer that
//! does not fit in the video memory free at the instant it is made lands in system memory and
//! stays there, and the driver's budget still counts it as video memory (`ares_vulkan`'s
//! `placement` module has the mechanism, #134). Where Linux reports what the kernel counts of
//! the process (DRM fdinfo), that shows; elsewhere the log says that it cannot be told.

use std::sync::Once;

use ares_core::units::{Bytes, MIB};
use ares_vulkan::{Device, KernelMemory, LargeAllocation, MemoryLayout};

/// Memory allocated for a device that lives elsewhere, from which the load warns.
const DISPLACED_WARNING: u64 = 64 * MIB;

/// Logs every large allocation of fresh memory on a Vulkan device from now on: at debug level,
/// and as a warning where the kernel placed it in system memory or the driver's budget had too
/// little room for it.
pub(crate) fn watch_allocations() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        ares_vulkan::on_large_allocation(|allocation| {
            let line = allocation_line(allocation);
            if displaced_most(allocation) || short(allocation) {
                tracing::warn!("{line}");
            } else {
                tracing::debug!("{line}");
            }
        });
    });
}

/// Whether the kernel placed most of `allocation` outside the region it was allocated for.
fn displaced_most(allocation: &LargeAllocation) -> bool {
    allocation.displaced.is_some_and(|bytes| bytes >= allocation.bytes / 2)
}

/// Whether the driver's budget left less free in the heap than `allocation` took, after the
/// wait: a driver may then place it in system memory (RADV does), or the next one.
fn short(allocation: &LargeAllocation) -> bool {
    allocation.free_at_allocation.is_some_and(|free| free < allocation.bytes)
}

/// The line of one large allocation.
fn allocation_line(a: &LargeAllocation) -> String {
    let free = match (a.free_before, a.free_at_allocation) {
        (Some(before), Some(at)) if a.waited.as_millis() > 0 => format!(
            "; the driver's budget left {} free in the heap, {} after waiting {} ms for memory \
             it was still giving back",
            Bytes(before),
            Bytes(at),
            a.waited.as_millis()
        ),
        (Some(before), _) => {
            format!("; the driver's budget left {} free in the heap", Bytes(before))
        }
        _ => String::new(),
    };
    let short = match short(a) {
        true => ", less than it needs: the driver may place it in system memory",
        false => "",
    };
    let kernel = match a.displaced {
        None => "; the kernel does not say where it lives".to_owned(),
        Some(0) => "; the kernel counts it where it was allocated".to_owned(),
        Some(bytes) if displaced_most(a) => format!(
            "; the kernel placed {} of it in system memory, which every step reads over the bus",
            Bytes(bytes)
        ),
        Some(bytes) => format!("; the kernel counts {} more outside their region", Bytes(bytes)),
    };
    let retried = match a.retried {
        true => "; made a second time, as the kernel had placed the first in system memory",
        false => "",
    };
    format!(
        "device {}: allocated {} of memory type {} ({}) in heap {} ({}, {}){free}{short}{retried}\
         {kernel}",
        a.device,
        Bytes(a.bytes),
        a.memory_type,
        a.type_flags,
        a.heap,
        Bytes(a.heap_bytes),
        a.heap_flags,
    )
}

/// Logs the heaps and memory types of `device` and the types the engine's buffers take there.
/// With it, what the kernel counts this process to hold there already: memory a load before
/// this one left behind, or that is not given back yet, shows.
pub(crate) fn describe_memory(device: &Device) {
    let held = match device.kernel_memory() {
        Some(kernel) => format!("; this process holds there now: {}", regions_line(&kernel)),
        None => String::new(),
    };
    tracing::info!("device {}: {}{held}", device.ordinal(), layout_line(&device.memory_layout()));
}

/// What the kernel counts per region: allocated for it, and resident there.
fn regions_line(kernel: &KernelMemory) -> String {
    let regions: Vec<String> = kernel
        .regions
        .iter()
        .map(|r| {
            let total = r.total.map_or("?".to_owned(), |b| Bytes(b).to_string());
            let resident = r.resident.map_or("?".to_owned(), |b| Bytes(b).to_string());
            format!("{} allocated {total}, resident {resident}", r.name)
        })
        .collect();
    format!("{} ({}, DRM fdinfo)", regions.join("; "), kernel.driver)
}

fn layout_line(layout: &MemoryLayout) -> String {
    let heaps: Vec<String> = layout
        .heaps
        .iter()
        .map(|h| format!("heap {} {} ({})", h.index, Bytes(h.bytes), h.flags))
        .collect();
    let types: Vec<String> = layout
        .types
        .iter()
        .map(|t| format!("{} {} in heap {}", t.index, t.flags, t.heap))
        .collect();
    let taken = |ty: Option<u32>| ty.map_or("none".to_owned(), |ty| format!("type {ty}"));
    format!(
        "memory {}; types {}; device buffers take {}, staging {}",
        heaps.join(", "),
        types.join(", "),
        taken(layout.device_buffers),
        taken(layout.staging),
    )
}

/// Logs what the driver's budget and the kernel count of this process on `device` after a
/// load, and warns where memory allocated for the device lives in system memory.
pub(crate) fn check_placement(device: &Device) {
    let ordinal = device.ordinal();
    let layout = device.memory_layout();
    let kernel = device.kernel_memory();
    let report = placement_report(ordinal, &layout, kernel.as_ref());
    for line in &report.lines {
        tracing::info!("{line}");
    }
    if let Some(warning) = &report.warning {
        tracing::warn!("{warning}");
    }
}

/// The lines of [`check_placement`], and its warning.
#[derive(Debug, PartialEq, Eq)]
struct PlacementReport {
    lines: Vec<String>,
    warning: Option<String>,
}

fn placement_report(
    ordinal: u32,
    layout: &MemoryLayout,
    kernel: Option<&KernelMemory>,
) -> PlacementReport {
    let heaps: Vec<String> = layout
        .heaps
        .iter()
        .map(|h| match (h.budget, h.usage) {
            (Some(budget), Some(usage)) => format!(
                "heap {} ({}, {}) holds {} of the process, budget {}",
                h.index,
                Bytes(h.bytes),
                h.flags,
                Bytes(usage),
                Bytes(budget)
            ),
            _ => format!("heap {} ({}, {}): no budget", h.index, Bytes(h.bytes), h.flags),
        })
        .collect();
    let mut lines = vec![format!(
        "device {ordinal}: by the driver's count (VK_EXT_memory_budget, which counts a buffer in \
         the heap of its type): {}",
        heaps.join("; ")
    )];
    let Some(kernel) = kernel else {
        lines.push(format!(
            "device {ordinal}: the kernel does not report where this process's memory lives \
             (no DRM fdinfo with memory counts for the device), so memory the driver moved to \
             system memory would not show here"
        ));
        return PlacementReport { lines, warning: None };
    };
    lines.push(format!("device {ordinal}: by the kernel's count: {}", regions_line(kernel)));
    let warning = kernel.displaced().filter(|&bytes| bytes >= DISPLACED_WARNING).map(|bytes| {
        let elsewhere: Vec<String> = kernel
            .regions
            .iter()
            .filter_map(|r| {
                let more = r.resident?.saturating_sub(r.total.unwrap_or(0));
                (more > 0).then(|| format!("{} in {}", Bytes(more), r.name))
            })
            .collect();
        format!(
            "device {ordinal}: {} of the memory the engine allocated for the device lives \
             elsewhere ({}): the kernel driver placed it in system memory, where every step reads \
             it over the bus, many times slower than video memory. A buffer lands there when it \
             does not fit in the video memory free at the moment it is made; free video memory \
             (other programs) and load again",
            Bytes(bytes),
            if elsewhere.is_empty() {
                "the kernel does not say where".to_owned()
            } else {
                elsewhere.join(", ")
            },
        )
    });
    PlacementReport { lines, warning }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use ares_vulkan::{HeapUse, MemoryTypeInfo, Region};

    use super::*;

    const KIB: u64 = 1 << 10;

    /// The RX 9070 XT of #134 with resizable BAR, as RADV describes it, after the 27B loaded.
    fn radv_layout() -> MemoryLayout {
        let heap = |index, bytes, flags: &str, usage| HeapUse {
            index,
            bytes,
            flags: flags.to_owned(),
            device_local: flags == "DEVICE_LOCAL",
            budget: Some(bytes),
            usage: Some(usage),
        };
        let ty = |index, flags: &str, heap| MemoryTypeInfo { index, flags: flags.to_owned(), heap };
        MemoryLayout {
            heaps: vec![
                heap(0, 31 << 30, "none", 5 * MIB),
                heap(1, 16304 * MIB, "DEVICE_LOCAL", 15160832 * KIB),
            ],
            types: vec![
                ty(0, "DEVICE_LOCAL", 1),
                ty(1, "DEVICE_LOCAL", 1),
                ty(2, "HOST_VISIBLE|HOST_COHERENT", 0),
                ty(3, "DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT", 1),
            ],
            device_buffers: Some(0),
            staging: Some(5),
        }
    }

    /// The kernel's count of the tester's `ares` (the numbers `amdgpu_top` showed).
    fn spilled() -> KernelMemory {
        KernelMemory {
            driver: "amdgpu".into(),
            regions: vec![
                Region {
                    name: "vram".into(),
                    total: Some(15160832 * KIB),
                    resident: Some(5060608 * KIB),
                },
                Region { name: "gtt".into(), total: Some(5 * MIB), resident: Some(10106880 * KIB) },
                Region { name: "cpu".into(), total: Some(0), resident: Some(0) },
            ],
        }
    }

    #[test]
    fn memory_placed_for_the_device_in_system_memory_is_warned_of_by_name() {
        let report = placement_report(0, &radv_layout(), Some(&spilled()));
        let warning = report.warning.expect("a warning");
        assert!(warning.starts_with("device 0: 9.63 GiB of the memory the engine allocated"));
        assert!(warning.contains("(9.63 GiB in gtt)"), "{warning}");
        assert!(report.lines[0].contains("heap 1 (15.92 GiB, DEVICE_LOCAL) holds 14.46 GiB"));
        assert!(report.lines[1].contains("vram allocated 14.46 GiB, resident 4.83 GiB; gtt"));
        assert!(report.lines[1].ends_with("(amdgpu, DRM fdinfo)"));
    }

    #[test]
    fn memory_where_it_was_allocated_or_unknown_is_not_warned_of() {
        let mut placed = spilled();
        placed.regions[0].resident = placed.regions[0].total;
        placed.regions[1].resident = Some(600 * MIB);
        assert_eq!(placement_report(0, &radv_layout(), Some(&placed)).warning, None);
        // Without the kernel's count: said, and no warning.
        let report = placement_report(1, &radv_layout(), None);
        assert_eq!(report.warning, None);
        assert!(report.lines[1].contains("the kernel does not report"));
    }

    #[test]
    fn an_allocation_the_kernel_placed_elsewhere_is_a_warning() {
        let mut arena = LargeAllocation {
            device: 0,
            bytes: 9800 * MIB,
            memory_type: 0,
            type_flags: "DEVICE_LOCAL".into(),
            heap: 1,
            heap_bytes: 16304 * MIB,
            heap_flags: "DEVICE_LOCAL".into(),
            free_before: Some(5 << 30),
            free_at_allocation: Some(14 << 30),
            waited: Duration::from_millis(7),
            displaced: Some(0),
            retried: false,
        };
        assert!(!displaced_most(&arena));
        let line = allocation_line(&arena);
        assert!(line.contains("memory type 0 (DEVICE_LOCAL) in heap 1 (15.92 GiB, DEVICE_LOCAL)"));
        assert!(line.contains("5.00 GiB free in the heap, 14.00 GiB after waiting 7 ms"), "{line}");
        assert!(line.ends_with("the kernel counts it where it was allocated"));
        arena.displaced = Some(9800 * MIB);
        assert!(displaced_most(&arena));
        assert!(allocation_line(&arena).contains("placed 9.57 GiB of it in system memory"));
        // Made once more, and in video memory the second time: said, but no warning.
        arena.displaced = Some(0);
        arena.retried = true;
        assert!(!displaced_most(&arena));
        assert!(allocation_line(&arena).ends_with("made a second time, as the kernel had placed the first in system memory; the kernel counts it where it was allocated"));
        arena.retried = false;
        // Too little room after the wait, where the kernel does not tell: said as well.
        arena.displaced = None;
        arena.free_at_allocation = Some(9 << 30);
        assert!(short(&arena));
        let line = allocation_line(&arena);
        assert!(line.contains("9.00 GiB after waiting 7 ms for memory it was still giving back, less than it needs: the driver may place it in system memory; the kernel does not say"), "{line}");
    }

    #[test]
    fn the_layout_line_names_heaps_types_and_choices() {
        let line = layout_line(&radv_layout());
        assert!(
            line.starts_with("memory heap 0 31.00 GiB (none), heap 1 15.92 GiB (DEVICE_LOCAL)")
        );
        assert!(line.contains("types 0 DEVICE_LOCAL in heap 1, 1 DEVICE_LOCAL in heap 1"));
        assert!(line.ends_with("device buffers take type 0, staging type 5"));
    }
}
