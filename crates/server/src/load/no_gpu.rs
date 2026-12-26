//! What a load says where no GPU can run it: what each way to a GPU lacks, CUDA and Vulkan, and
//! what to do about it, in one message. An operator who named the backend hears of that one alone.

use ares_cuda::DeviceInfo;

use super::devices::{NO_KERNELS, default_backend, old_driver};
use super::{LoadError, refuse};
use crate::plan::{Backend, LoadOptions};

/// The CUDA driver's code for "no CUDA-capable device is detected".
pub(super) const CUDA_NO_DEVICE: i32 = 100;

/// `VK_ERROR_INCOMPATIBLE_DRIVER`: what the Vulkan loader answers where it finds no driver, or none
/// that loads.
const VULKAN_NO_DRIVER: i32 = -9;

/// The devices the CUDA driver reports, for a load on CUDA: one at least.
pub(super) fn cuda_devices() -> Result<Vec<DeviceInfo>, LoadError> {
    let found = ares_cuda::devices();
    let lacks = match &found {
        Ok(known) => known.is_empty(),
        Err(ares_cuda::Error::LibraryNotFound(_) | ares_cuda::Error::DriverTooOld { .. }) => true,
        Err(error) => error.code() == Some(CUDA_NO_DEVICE),
    };
    if lacks {
        let cuda = cuda_lacks(found, ares_cuda::BUILT_CLASSES);
        return Err(refuse(message(Some(&cuda), None)));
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
/// Vulkan was the default's choice, CUDA was no way either, and the refusal says why.
pub(super) fn no_vulkan(options: &LoadOptions, vulkan: &str) -> LoadError {
    let named: Option<Backend> = options.backend.or(options.device_backend);
    let cuda = match named {
        Some(_) => None,
        None => Some(cuda_lacks(ares_cuda::devices(), ares_cuda::BUILT_CLASSES)),
    };
    refuse(message(cuda.as_deref(), Some(vulkan)))
}

/// The message, of what the backends lack that the load could have used.
fn message(cuda: Option<&str>, vulkan: Option<&str>) -> String {
    let lacks = match (cuda, vulkan) {
        (Some(cuda), Some(vulkan)) => format!(". CUDA: {cuda}. Vulkan: {vulkan}"),
        (Some(cuda), None) => format!(" through CUDA: {cuda}"),
        (None, Some(vulkan)) => format!(" through Vulkan: {vulkan}"),
        (None, None) => String::new(),
    };
    format!("No GPU that Ares can use{lacks}. ares --list-devices shows what is found.")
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
        Err(Error::LibraryNotFound(why)) if is_absent(&why, "libcuda.so.1") => {
            // NVIDIA's container toolkit is what puts the library into a container.
            format!(
                "no NVIDIA driver found (libcuda.so.1); {}, and a container needs --gpus all",
                needs()
            )
        }
        Err(error @ Error::LibraryNotFound(_)) => format!("{error}; {}", needs()),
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
        ares_cuda::Error::LibraryNotFound(why)
    }

    /// Each cause of CUDA with each of Vulkan: one message of one line names both, with what each
    /// lacks and what to do; a named backend's names that one alone.
    #[test]
    fn each_combination_of_causes_is_told_with_both_ways() {
        let old = || ares_cuda::Error::DriverTooOld { found: (12, 8), needed: (13, 0) };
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
                let said = message(Some(&lacks), Some(vulkan));
                assert_eq!(
                    said,
                    format!("No GPU that Ares can use. CUDA: {cuda}. Vulkan: {vulkan}{END}")
                );
                let named = message(None, Some(vulkan));
                assert_eq!(
                    named,
                    format!("No GPU that Ares can use through Vulkan: {vulkan}{END}")
                );
            }
            let named = message(Some(&lacks), None);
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

    /// Without `--backend` the refusal has CUDA's reason beside Vulkan's; with it, or with devices
    /// named by their backend, it has Vulkan's alone.
    #[test]
    fn a_named_backend_is_the_only_one_told() {
        let mut options = LoadOptions::new("");
        let said = no_vulkan(&options, "nothing").to_string();
        assert!(said.starts_with("No GPU that Ares can use. CUDA: "), "{said}");
        assert!(said.ends_with(&format!(". Vulkan: nothing{END}")), "{said}");
        let alone = format!("No GPU that Ares can use through Vulkan: nothing{END}");
        options.backend = Some(Backend::Vulkan);
        assert_eq!(no_vulkan(&options, "nothing").to_string(), alone);
        (options.backend, options.device_backend) = (None, Some(Backend::Vulkan));
        assert_eq!(no_vulkan(&options, "nothing").to_string(), alone);
    }
}
