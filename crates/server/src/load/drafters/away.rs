//! The device a mixture's DFlash drafter may have of its own (`--draft-device`): one of the machine
//! that the `--devices` of a load leave unused.
//!
//! The drafter there frees the head's device of its weights, ring and scratch (more slots for
//! experts there), and costs the step that only drafts the other device's speed and the copies
//! between the two. Which of the two wins depends on the devices, the model and the drafter, so the
//! first load measures it, as one of the lineups it compares (`super::survey`).
//! `--draft-device` names the device, or `head`, and measures nothing.

use crate::load::mixture::split_by_layers;
use crate::plan::{Backend, LoadOptions};

/// A device of the machine: its backend and its driver's number.
pub(super) type Device = (Backend, u32);

/// The device the drafter of a load with `options` may run on: a device of the load's backend
/// that `--devices` leaves out, on a GPU the load does not use ([`free_among`]): on CUDA and
/// HIP one of a class this build runs, on Vulkan a discrete GPU (an integrated one would draft slower than the
/// model's card).
pub(super) fn free_device(options: &LoadOptions) -> Option<Device> {
    options.devices.as_ref()?;
    if split_by_layers(options) {
        return None;
    }
    let (backend, _) = crate::load::devices::backend_of(options).ok()?;
    let candidates: Vec<Candidate> = match backend.vendor() {
        Some(vendor) => ares_cuda::devices_of(vendor)
            .ok()?
            .iter()
            .map(|info| Candidate {
                ordinal: info.ordinal,
                room: (info.check_class().is_ok() && !info.is_integrated())
                    .then(|| crate::load::vram::room_before(info)),
                uuid: info.uuid,
                pci: None,
            })
            .collect(),
        // Vulkan says what a device has free only once it is open: its size stands for its room
        // here, and the measurement decides.
        None => ares_vulkan::devices()
            .ok()?
            .iter()
            .map(|info| Candidate {
                ordinal: info.ordinal,
                room: (info.device_type == ares_vulkan::DeviceType::Discrete)
                    .then_some(info.total_memory),
                uuid: info.uuid,
                pci: info.pci.map(|p| [p.domain, p.bus, p.device, p.function]),
            })
            .collect(),
    };
    free_among(options, &candidates).map(|ordinal| (backend, ordinal))
}

/// A device of the load's backend, as [`free_among`] weighs it.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    ordinal: u32,
    /// What the drafter would have there; `None` where it does not go there (a class this build
    /// does not run, a GPU that is not discrete).
    room: Option<u64>,
    /// The GPU it is: Vulkan lists one GPU once for each driver that runs it (RADV and AMDVLK),
    /// under two numbers with the same `deviceUUID` and PCI address.
    uuid: [u8; 16],
    pci: Option<[u32; 4]>,
}

impl Candidate {
    /// Whether the two are one GPU. A UUID of zeros, which some drivers give, says nothing.
    fn same_gpu(&self, other: &Candidate) -> bool {
        (self.uuid != [0; 16] && self.uuid == other.uuid)
            || (self.pci.is_some() && self.pci == other.pci)
    }
}

/// Of the devices `candidates` of the load's backend, the one with the most room that a load
/// with `options` does not use, neither by its number nor by its GPU; `None` where `--devices`
/// is not given (a load takes every device) or leaves none out.
fn free_among(options: &LoadOptions, candidates: &[Candidate]) -> Option<u32> {
    let named = options.devices.as_ref()?;
    let used: Vec<&Candidate> = candidates.iter().filter(|c| named.contains(&c.ordinal)).collect();
    candidates
        .iter()
        .filter(|c| !named.contains(&c.ordinal) && !used.iter().any(|u| u.same_gpu(c)))
        .filter_map(|c| c.room.map(|room| (c.ordinal, room)))
        .max_by_key(|(_, room)| *room)
        .map(|(ordinal, _)| ordinal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::SplitKind;

    /// A device of `ordinal` with `room` on the GPU `gpu` (its UUID and PCI address).
    fn candidate(ordinal: u32, room: Option<u64>, gpu: u8) -> Candidate {
        Candidate { ordinal, room, uuid: [gpu; 16], pci: Some([0, u32::from(gpu), 0, 0]) }
    }

    #[test]
    fn the_free_device_is_one_the_load_leaves_out_with_the_most_room() {
        let rooms = [
            candidate(0, Some(10 << 30), 1),
            candidate(1, Some(11 << 30), 2),
            candidate(2, Some(4 << 30), 3),
            candidate(3, None, 4),
        ];
        let mut options = LoadOptions::new("m");
        assert_eq!(free_among(&options, &rooms), None, "a load takes every device");
        options.devices = Some(vec![0]);
        assert_eq!(free_among(&options, &rooms), Some(1));
        options.devices = Some(vec![1, 0]);
        assert_eq!(free_among(&options, &rooms), Some(2));
        options.devices = Some(vec![0, 1, 2]);
        assert_eq!(free_among(&options, &rooms), None, "the drafter does not go to device 3");
    }

    /// A mixture split by layers keeps its DFlash drafter on the device with the head, so the
    /// survey does not offer a card of its own even where the load leaves one unused: where
    /// `--split layer` asks for the layers, and where the named devices can share none.
    #[test]
    fn a_layer_split_offers_no_free_device_of_its_own() {
        let mut options = LoadOptions::new("m");
        options.backend = Some(Backend::Cuda);
        assert!(!split_by_layers(&options), "no device is named");
        options.devices = Some(vec![0, 1]);
        assert!(!split_by_layers(&options), "two CUDA devices may share every layer");
        for backend in [Backend::Vulkan, Backend::Hip] {
            options.backend = Some(backend);
            assert!(split_by_layers(&options), "{} devices share no layer", backend.name());
        }
        options.split = Some(SplitKind::Single);
        assert!(!split_by_layers(&options));
        options.split = None;
        options.backend = Some(Backend::Cuda);
        options.devices = Some(vec![0, 1, 2]);
        assert!(split_by_layers(&options), "more than two share every layer only when asked");
        assert_eq!(free_device(&options), None);
        options.split = Some(SplitKind::Tensor);
        assert!(!split_by_layers(&options));
        options.devices = Some(vec![0, 1]);
        options.split = Some(SplitKind::Layer);
        assert!(split_by_layers(&options));
        assert_eq!(free_device(&options), None);
    }

    /// One AMD card under RADV and AMDVLK is two Vulkan devices of one GPU: with the model on
    /// one of them, the other is not a device of the drafter's own, by its UUID or its PCI
    /// address alone.
    #[test]
    fn a_device_of_the_models_gpu_under_another_driver_is_not_free() {
        let mut options = LoadOptions::new("m");
        options.devices = Some(vec![0]);
        let twins = [candidate(0, Some(16 << 30), 1), candidate(1, Some(16 << 30), 1)];
        assert_eq!(free_among(&options, &twins), None);
        let other = [twins[0], twins[1], candidate(2, Some(8 << 30), 2)];
        assert_eq!(free_among(&options, &other), Some(2));
        let by_uuid = [twins[0], Candidate { pci: None, ..twins[1] }];
        assert_eq!(free_among(&options, &by_uuid), None, "the same UUID");
        let by_pci = [twins[0], Candidate { uuid: [9; 16], ..twins[1] }];
        assert_eq!(free_among(&options, &by_pci), None, "the same PCI address");
        let unknown = [
            Candidate { uuid: [0; 16], pci: None, ..twins[0] },
            Candidate { uuid: [0; 16], pci: None, ..twins[1] },
        ];
        assert_eq!(free_among(&options, &unknown), Some(1), "UUIDs of zeros say nothing");
    }
}
