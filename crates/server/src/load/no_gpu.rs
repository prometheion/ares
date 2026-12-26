//! What a load says where no GPU can run it: what each way to a GPU lacks, CUDA, Vulkan and, in a
//! build with kernels for AMD's cards, HIP, and what to do about it, in one message. An operator
//! who named the backend hears of that one alone.

use ares_cuda::{AmdGpu, DeviceInfo, Vendor};

use super::devices::{NO_HIP_KERNELS, NO_KERNELS, card_names, default_backend, old_driver};
use super::{LoadError, join, refuse};
use crate::plan::{Backend, LoadOptions};

/// The code of the CUDA driver, and of HIP, for "no capable device is detected".
pub(super) const CUDA_NO_DEVICE: i32 = 100;

/// `VK_ERROR_INCOMPATIBLE_DRIVER`: what the Vulkan loader answers where it finds no driver, or none
/// that loads.
const VULKAN_NO_DRIVER: i32 = -9;

/// The devices the driver of `backend` (CUDA or HIP) reports, for a load on it: one at least.
/// Without kernels for AMD's cards HIP is not loaded.
pub(super) fn native_devices(backend: Backend) -> Result<Vec<DeviceInfo>, LoadError> {
    use ares_cuda::Error;
    let hip = backend == Backend::Hip;
    if hip && ares_cuda::BUILT_GFX.is_empty() {
        return Err(refuse(message(&[(backend, NO_HIP_KERNELS.to_owned())])));
    }
    let found = ares_cuda::devices_of(if hip { Vendor::Amd } else { Vendor::Nvidia });
    let lacks = match &found {
        Ok(known) => known.is_empty(),
        Err(Error::LibraryNotFound(..) | Error::DriverTooOld { .. }) => true,
        Err(error) => error.code() == Some(CUDA_NO_DEVICE),
    };
    if lacks {
        let why = if hip { hip_lacks(found) } else { cuda_lacks(found, ares_cuda::BUILT_CLASSES) };
        return Err(refuse(message(&[(backend, why)])));
    }
    Ok(found?)
}

/// The devices the Vulkan loader reports, for a load with `options` on Vulkan: one at least.
pub(super) fn vulkan_devices(
    options: &LoadOptions,
) -> Result<Vec<ares_vulkan::DeviceInfo>, LoadError> {
    let error = match ares_vulkan::devices() {
        Ok(known) if !known.is_empty() => return Ok(known),
        found => found.err(),
    };
    Err(no_vulkan(options, &vulkan_lacks(error.as_ref())))
}

/// The refusal of a load with `options` that Vulkan cannot run, since it lacks `vulkan`. Where
/// Vulkan was the default's choice, CUDA was no way either, nor HIP in a build with kernels for
/// AMD's cards, and the refusal says why.
pub(super) fn no_vulkan(options: &LoadOptions, vulkan: &str) -> LoadError {
    let mut lacks = Vec::new();
    if options.backend.or(options.device_backend).is_none() {
        let cuda = ares_cuda::devices_of(Vendor::Nvidia);
        lacks.push((Backend::Cuda, cuda_lacks(cuda, ares_cuda::BUILT_CLASSES)));
        let hip = || ares_cuda::devices_of(Vendor::Amd);
        let why = hip_not_taken(&ares_cuda::amd_gpus(), ares_cuda::BUILT_GFX, hip);
        lacks.extend(why.map(|why| (Backend::Hip, why)));
    }
    lacks.push((Backend::Vulkan, vulkan.to_owned()));
    refuse(message(&lacks))
}

/// The message, of what the backends lack that the load could have used.
fn message(lacks: &[(Backend, String)]) -> String {
    let lacks = match lacks {
        [(backend, why)] => format!(" through {}: {why}", backend.name()),
        _ => lacks.iter().map(|(backend, why)| format!(". {}: {why}", backend.name())).collect(),
    };
    format!("No GPU that Ares can use{lacks}. ares --list-devices shows what is found.")
}

/// Why the default did not take HIP, in a build with kernels for the AMD targets `built`, on a
/// machine whose AMD GPUs Linux knows as `cards`; `None` in a build without such kernels,
/// where HIP is no way to a GPU. An integrated GPU does not count, as in the default's own
/// choice ([`card_names`]). `hip` asks HIP for its devices, and is called only where there is a
/// card for it.
fn hip_not_taken(
    cards: &[AmdGpu],
    built: &[&str],
    hip: impl FnOnce() -> ares_cuda::Result<Vec<DeviceInfo>>,
) -> Option<String> {
    if built.is_empty() {
        return None;
    }
    let Some(names) = card_names(cards, built) else {
        return Some(format!(
            "Linux reports no AMD card of a target this build has kernels for ({}); integrated \
             GPUs are left out",
            built.join(", ")
        ));
    };
    let of_a_card =
        |info: &DeviceInfo| !info.is_integrated() && info.gfx.is_some_and(|gfx| gfx.runs(built));
    Some(match hip() {
        Ok(known) if known.iter().any(of_a_card) => {
            format!(
                "--backend hip tries the kernels this build has for {names}, which are for \
                 testers so far"
            )
        }
        found => hip_lacks(found),
    })
}

/// Why HIP runs no GPU here, by what it reported, for a build with kernels for AMD's cards.
fn hip_lacks(found: ares_cuda::Result<Vec<DeviceInfo>>) -> String {
    use ares_cuda::Error;
    let no_device = "ROCm finds no card; it needs Linux's amdgpu driver and a user who may open \
                     /dev/kfd and /dev/dri/renderD* (the groups render and video)";
    match found {
        Err(Error::LibraryNotFound(_, why)) if is_absent(&why, "libamdhip64.so.7") => {
            "no ROCm found (libamdhip64.so.7), and HIP needs ROCm 7 or newer".to_owned()
        }
        Err(error @ Error::LibraryNotFound(..)) => {
            format!("{error}; HIP needs ROCm 7 or newer")
        }
        Err(error) if error.code() == Some(CUDA_NO_DEVICE) => no_device.to_owned(),
        Err(error) => error.to_string(),
        Ok(known) => {
            let refused = known.iter().filter_map(|info| info.check_class().err());
            let refused = join(refused, "; ");
            if refused.is_empty() { no_device.to_owned() } else { refused }
        }
    }
}

/// Why CUDA runs no GPU here, by what its driver reported, for a build with code for `classes`.
fn cuda_lacks(found: ares_cuda::Result<Vec<DeviceInfo>>, classes: &[(u32, u32)]) -> String {
    use ares_cuda::Error;
    if classes.is_empty() {
        // No driver brings CUDA to it.
        return NO_KERNELS.to_owned();
    }
    let needs = || format!("NVIDIA cards need {}", ares_cuda::driver_series_needed());
    let no_device = "the NVIDIA driver finds no card; nvidia-smi should list it, and a container \
                     needs --gpus all";
    match found {
        Err(Error::LibraryNotFound(_, why)) if is_absent(&why, "libcuda.so.1") => {
            // NVIDIA's container toolkit is what puts the library into a container.
            format!(
                "no NVIDIA driver found (libcuda.so.1); {}, and a container needs --gpus all",
                needs()
            )
        }
        Err(error @ Error::LibraryNotFound(..)) => format!("{error}; {}", needs()),
        Err(error @ Error::DriverTooOld { .. }) => old_driver(&error, classes),
        Err(error) if error.code() == Some(CUDA_NO_DEVICE) => no_device.to_owned(),
        Ok(known) if known.is_empty() => no_device.to_owned(),
        found => match default_backend(found, false) {
            Ok((_, why)) | Err(why) => why,
        },
    }
}

/// Why Vulkan runs no GPU here, by the `error` of its loader; without one it reported no device.
fn vulkan_lacks(error: Option<&ares_vulkan::Error>) -> String {
    use ares_vulkan::Error;
    match error {
        Some(Error::LibraryNotFound(why)) if is_absent(why, "libvulkan.so.1") => {
            "no loader found (libvulkan.so.1); on Ubuntu install libvulkan1, and \
             mesa-vulkan-drivers for an AMD card"
                .to_owned()
        }
        Some(error) if error.code() == Some(VULKAN_NO_DRIVER) => {
            "the loader finds no driver that works (ERROR_INCOMPATIBLE_DRIVER); on Ubuntu install \
             mesa-vulkan-drivers for an AMD card, or libegl1 beside NVIDIA's driver"
                .to_owned()
        }
        Some(error) => error.to_string(),
        None => "its drivers report no GPU; an AMD card needs mesa-vulkan-drivers (Ubuntu) and a \
                 user who may open /dev/dri/renderD* (the group render)"
            .to_owned(),
    }
}

/// Whether `why`, the dynamic linker's words, says that `library` itself is not there: not that
/// a file of that name does not load, nor that another library it needs is missing.
fn is_absent(why: &str, library: &str) -> bool {
    let why = why.strip_prefix(&format!("{library}: ")).unwrap_or(why);
    let why = why.strip_prefix(&format!("{library}: ")).unwrap_or(why);
    why.starts_with("cannot open shared object file: No such file")
}

#[cfg(test)]
mod tests {
    use super::super::devices::tests::cuda_card;
    use super::*;

    const CLASSES: &[(u32, u32)] = &[(8, 6), (8, 9)];
    const END: &str = ". ares --list-devices shows what is found.";
    /// As the dynamic linker says it, behind the name each crate puts before it.
    const NOT_THERE: &str = "cannot open shared object file: No such file or directory";

    fn cuda_error(code: i32, name: &str) -> ares_cuda::Error {
        let (name, description) = (name.to_owned(), "a description".to_owned());
        ares_cuda::Error::Driver { call: "cuInit", code, name, description }
    }

    fn no_library(why: String) -> ares_cuda::Error {
        ares_cuda::Error::LibraryNotFound(Vendor::Nvidia, why)
    }

    /// Each cause of CUDA with each of Vulkan: one message of one line names both, with what each
    /// lacks and what to do; a named backend's names that one alone.
    #[test]
    fn each_combination_of_causes_is_told_with_both_ways() {
        let old = || ares_cuda::Error::DriverTooOld {
            vendor: Vendor::Nvidia,
            found: (12, 8),
            needed: (13, 0),
        };
        let cuda = [
            (
                Err(no_library(format!("libcuda.so.1: libcuda.so.1: {NOT_THERE}"))),
                "no NVIDIA driver found (libcuda.so.1); NVIDIA cards need the driver of the 580 \
                 series or newer, and a container needs --gpus all",
            ),
            (
                Err(old()),
                "the CUDA driver implements CUDA 12.8, and this build needs 13.0 or newer (an \
                 NVIDIA driver of the 580 series or newer); a newer driver runs a GPU of compute \
                 capability 8.6 or 8.9 through CUDA",
            ),
            (
                Err(cuda_error(100, "CUDA_ERROR_NO_DEVICE")),
                "the NVIDIA driver finds no card; nvidia-smi should list it, and a container \
                 needs --gpus all",
            ),
            (
                Ok(Vec::new()),
                "the NVIDIA driver finds no card; nvidia-smi should list it, and a container \
                 needs --gpus all",
            ),
        ];
        let no_driver = ares_vulkan::Error::Vulkan {
            call: "vkCreateInstance",
            code: -9,
            name: "ERROR_INCOMPATIBLE_DRIVER".to_owned(),
        };
        let no_loader = ares_vulkan::Error::LibraryNotFound(format!("libvulkan.so.1: {NOT_THERE}"));
        let vulkan = [
            (
                Some(no_loader),
                "no loader found (libvulkan.so.1); on Ubuntu install libvulkan1, and \
                 mesa-vulkan-drivers for an AMD card",
            ),
            (
                Some(no_driver),
                "the loader finds no driver that works (ERROR_INCOMPATIBLE_DRIVER); on Ubuntu \
                 install mesa-vulkan-drivers for an AMD card, or libegl1 beside NVIDIA's driver",
            ),
            (
                None,
                "its drivers report no GPU; an AMD card needs mesa-vulkan-drivers (Ubuntu) and a \
                 user who may open /dev/dri/renderD* (the group render)",
            ),
        ];
        for (found, cuda) in cuda {
            let lacks = cuda_lacks(found, CLASSES);
            assert_eq!(lacks, cuda);
            for (error, vulkan) in &vulkan {
                assert_eq!(vulkan_lacks(error.as_ref()), *vulkan);
                let said = message(&[
                    (Backend::Cuda, lacks.clone()),
                    (Backend::Vulkan, (*vulkan).to_owned()),
                ]);
                assert_eq!(
                    said,
                    format!("No GPU that Ares can use. CUDA: {cuda}. Vulkan: {vulkan}{END}")
                );
                let named = message(&[(Backend::Vulkan, (*vulkan).to_owned())]);
                assert_eq!(
                    named,
                    format!("No GPU that Ares can use through Vulkan: {vulkan}{END}")
                );
            }
            let named = message(&[(Backend::Cuda, lacks)]);
            assert_eq!(named, format!("No GPU that Ares can use through CUDA: {cuda}{END}"));
        }
    }

    /// What is there and does not work is not called missing, and nobody is sent for a driver that
    /// would not help.
    #[test]
    fn a_library_that_does_not_load_and_a_build_without_kernels_are_told_as_they_are() {
        // Another library that it needs, a broken file, a file ARES_LIBCUDA names.
        for why in [
            format!("libcuda.so.1: libnvidia.so.9: {NOT_THERE}"),
            "libcuda.so.1: /usr/lib/libcuda.so.1: file too short".to_owned(),
            format!("/opt/libcuda.so.1: /opt/libcuda.so.1: {NOT_THERE}"),
        ] {
            let said = cuda_lacks(Err(no_library(why.clone())), CLASSES);
            assert!(said.contains(&why) && said.contains("580 series"), "{said}");
        }
        let broken = "/usr/lib/libvulkan.so.1: file too short".to_owned();
        let said = vulkan_lacks(Some(&ares_vulkan::Error::LibraryNotFound(broken.clone())));
        assert!(said.contains(&broken) && !said.contains("install"), "{said}");
        let missing = no_library(format!("libcuda.so.1: libcuda.so.1: {NOT_THERE}"));
        assert_eq!(cuda_lacks(Err(missing), &[]), NO_KERNELS);
        if !ares_cuda::BUILT_CLASSES.is_empty() {
            let said = cuda_lacks(Ok(vec![cuda_card(0, (7, 0))]), CLASSES);
            assert!(said.contains("device 0 (Card 0, compute capability 7.0)"), "{said}");
        }
    }

    /// HIP is a way to a GPU only in a build with kernels for AMD's cards: there the message says
    /// why it was not taken, and HIP is asked only where Linux knows a card for it.
    #[test]
    fn hip_is_told_in_a_build_that_has_it() {
        let gpu = |gfx| AmdGpu {
            pci: ares_cuda::PciAddress { domain: 0, bus: 3, device: 0 },
            gfx: ares_cuda::Gfx(gfx),
            gpu_id: 1,
        };
        let reported =
            |gfx: u32| DeviceInfo { gfx: Some(ares_cuda::Gfx(gfx)), ..cuda_card(0, (0, 0)) };
        let not_asked = || -> ares_cuda::Result<Vec<DeviceInfo>> { panic!("HIP was asked") };
        let built = ["gfx11-generic", "gfx12-generic"];
        assert_eq!(hip_not_taken(&[gpu(0x1201)], &[], not_asked), None);
        // No AMD GPU, one this build has no code for, or only an integrated one, which the log's
        // reason for Vulkan leaves out too.
        for cards in [vec![], vec![gpu(0x1030)], vec![gpu(0x1103)]] {
            let said = hip_not_taken(&cards, &built, not_asked).unwrap();
            assert!(said.contains("kernels for (gfx11-generic, gfx12-generic)"), "{said}");
            assert!(said.contains("integrated GPUs are left out"), "{said}");
        }
        let cards = [gpu(0x1201), gpu(0x1201)];
        let told = |found| hip_not_taken(&cards, &built, move || found).unwrap();
        let said = told(Ok(vec![reported(0x1201)]));
        assert!(said.starts_with("--backend hip tries the kernels"), "{said}");
        assert_eq!(said.matches("RDNA 4").count(), 1, "{said}");
        // ROCm reports the integrated GPU beside the card, and not the card.
        let said = told(Ok(vec![reported(0x1103)]));
        assert!(!said.contains("tries the kernels"), "{said}");
        let amd = |why: String| ares_cuda::Error::LibraryNotFound(Vendor::Amd, why);
        let missing = amd(format!("libamdhip64.so.7: libamdhip64.so.7: {NOT_THERE}"));
        let missing = told(Err(missing));
        assert_eq!(missing, "no ROCm found (libamdhip64.so.7), and HIP needs ROCm 7 or newer");
        let said = told(Err(amd("libamdhip64.so.7: file too short".to_owned())));
        assert!(said.contains("file too short") && said.contains("ROCm 7"), "{said}");
        let old =
            ares_cuda::Error::DriverTooOld { vendor: Vendor::Amd, found: (6, 4), needed: (7, 0) };
        let said = told(Err(old));
        assert!(said.contains("HIP 6.4") && !said.contains("NVIDIA"), "{said}");
        for found in [Ok(Vec::new()), Err(cuda_error(100, "hipErrorNoDevice"))] {
            let said = told(found);
            assert!(said.contains("ROCm finds no card") && said.contains("/dev/kfd"), "{said}");
        }
        let said = message(&[
            (Backend::Cuda, "a".to_owned()),
            (Backend::Hip, "b".to_owned()),
            (Backend::Vulkan, "c".to_owned()),
        ]);
        assert_eq!(said, format!("No GPU that Ares can use. CUDA: a. HIP: b. Vulkan: c{END}"));
    }

    /// `--backend hip` in a build without kernels for AMD's cards: the refusal is HIP's alone and
    /// names the way that is left.
    #[test]
    fn hip_named_in_a_build_without_it_is_told_the_other_way() {
        if ares_cuda::BUILT_GFX.is_empty() {
            let said = native_devices(Backend::Hip).unwrap_err().to_string();
            assert!(said.starts_with("No GPU that Ares can use through HIP: this build"), "{said}");
            assert!(said.contains("--backend vulkan") && !said.contains("CUDA:"), "{said}");
        }
    }

    /// Without `--backend` the refusal has CUDA's reason beside Vulkan's, and HIP's in a build with
    /// kernels for AMD's cards alone; with it, or with devices named by their backend, it has
    /// Vulkan's alone.
    #[test]
    fn a_named_backend_is_the_only_one_told() {
        let mut options = LoadOptions::new("");
        let said = no_vulkan(&options, "nothing").to_string();
        assert!(said.starts_with("No GPU that Ares can use. CUDA: "), "{said}");
        assert!(said.ends_with(&format!(". Vulkan: nothing{END}")), "{said}");
        assert_eq!(said.contains(". HIP: "), !ares_cuda::BUILT_GFX.is_empty(), "{said}");
        let alone = format!("No GPU that Ares can use through Vulkan: nothing{END}");
        options.backend = Some(Backend::Vulkan);
        assert_eq!(no_vulkan(&options, "nothing").to_string(), alone);
        (options.backend, options.device_backend) = (None, Some(Backend::Vulkan));
        assert_eq!(no_vulkan(&options, "nothing").to_string(), alone);
    }
}
