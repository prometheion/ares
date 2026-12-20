//! Which drivers and architectures may use a device's cooperative matrices and its integer dot
//! products, decided from what the device reports (never its name).
//!
//! The architecture classes and the drivers' known faults are taken from llama.cpp
//! (<https://github.com/ggml-org/llama.cpp>, ggml/src/ggml-vulkan/ggml-vulkan.cpp at commit
//! 075e6c75d97b12089026c8cfa78256ae3ba183da, MIT): `get_device_architecture`,
//! `ggml_vk_khr_cooperative_matrix_support` and `ggml_vk_integer_dot_broken`.
//!
//! Everything here is a pure function of [`DeviceFacts`], so the host tests build the facts of
//! any device, also of ones no machine here has.

use std::fmt;

use ash::vk;

/// PCI vendor ids.
const AMD: u32 = 0x1002;
const INTEL: u32 = 0x8086;
const NVIDIA: u32 = 0x10de;
const QUALCOMM: u32 = 0x5143;

/// What the gate reads of a device: its vendor, driver and the properties its architecture
/// shows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceFacts {
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    /// `VkPhysicalDeviceVulkan12Properties::driverId` (0 below Vulkan 1.2).
    pub(crate) driver: vk::DriverId,
    /// Whether it is a discrete GPU.
    pub(crate) discrete: bool,
    /// `minSubgroupSize` and `maxSubgroupSize`, where `VK_EXT_subgroup_size_control` is listed.
    pub(crate) subgroup_range: Option<(u32, u32)>,
    /// `wavefrontsPerSimd`, where `VK_AMD_shader_core_properties` is listed.
    pub(crate) wavefronts_per_simd: Option<u32>,
    /// `shaderWarpsPerSM`, where `VK_NV_shader_sm_builtins` is listed.
    pub(crate) warps_per_sm: Option<u32>,
    /// Whether `VK_EXT_shader_float8` is listed.
    pub(crate) float8: bool,
    /// The packed 8-bit dot products that are accelerated, where
    /// `VK_KHR_shader_integer_dot_product` is listed.
    pub(crate) dot_product: Option<DotFacts>,
    /// Whether `VK_KHR_cooperative_matrix` is listed (the extension: llama.cpp tells the
    /// architectures before Turing by it).
    pub(crate) cooperative_matrix: bool,
    /// Whether `VK_QCOM_cooperative_matrix_conversion` is listed.
    pub(crate) qualcomm_conversion: bool,
}

/// `integerDotProduct4x8BitPackedSignedAccelerated` and
/// `integerDotProduct4x8BitPackedMixedSignednessAccelerated`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DotFacts {
    pub(crate) signed: bool,
    pub(crate) mixed: bool,
}

/// The class of a GPU's architecture, as far as the properties of its driver tell it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    AmdGcn,
    AmdRdna1,
    AmdRdna2,
    AmdRdna3,
    AmdRdna4,
    IntelXe1,
    /// Xe2, and Xe3 after it: the same subgroup width.
    IntelXe2,
    NvidiaPreTuring,
    NvidiaTuring,
    /// Ampere, Ada, Blackwell: llama.cpp tells no more than "not Turing"; Ares tells them by
    /// the warps per SM that `VK_NV_shader_sm_builtins` reports (48 and more).
    NvidiaAfterTuring,
    QualcommAdreno,
    /// Not told by the properties of the device.
    Other,
}

impl fmt::Display for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Architecture::AmdGcn => "GCN",
            Architecture::AmdRdna1 => "RDNA1",
            Architecture::AmdRdna2 => "RDNA2",
            Architecture::AmdRdna3 => "RDNA3",
            Architecture::AmdRdna4 => "RDNA4",
            Architecture::IntelXe1 => "Xe1",
            Architecture::IntelXe2 => "Xe2",
            Architecture::NvidiaPreTuring => "pre-Turing",
            Architecture::NvidiaTuring => "Turing",
            Architecture::NvidiaAfterTuring => "after Turing",
            Architecture::QualcommAdreno => "Adreno with matrix units",
            Architecture::Other => "an architecture its properties do not tell",
        })
    }
}

/// The architecture of a device, from the facts its driver reports, as llama.cpp's
/// `get_device_architecture` tells it.
pub(crate) fn architecture(facts: &DeviceFacts) -> Architecture {
    match facts.vendor_id {
        AMD => {
            let Some((least, most)) = facts.subgroup_range else {
                return Architecture::AmdGcn;
            };
            let Some(wavefronts) = facts.wavefronts_per_simd else {
                return Architecture::Other;
            };
            match (least, most) {
                (64, 64) => Architecture::AmdGcn,
                (32, 64) if wavefronts == 20 => Architecture::AmdRdna1,
                (32, 64) if facts.float8 => Architecture::AmdRdna4,
                (32, 64) if facts.dot_product.is_some_and(|dot| dot.mixed) => {
                    Architecture::AmdRdna3
                }
                (32, 64) => Architecture::AmdRdna2,
                _ => Architecture::Other,
            }
        }
        INTEL => match (facts.subgroup_range, facts.dot_product) {
            (Some((16, _)), Some(_)) => Architecture::IntelXe2,
            (Some((8, _)), Some(dot)) if dot.signed => Architecture::IntelXe1,
            _ => Architecture::Other,
        },
        NVIDIA => match facts.warps_per_sm {
            _ if !facts.cooperative_matrix => Architecture::NvidiaPreTuring,
            Some(32) => Architecture::NvidiaTuring,
            Some(_) => Architecture::NvidiaAfterTuring,
            None => Architecture::Other,
        },
        QUALCOMM if facts.cooperative_matrix && facts.qualcomm_conversion => {
            Architecture::QualcommAdreno
        }
        _ => Architecture::Other,
    }
}

/// What the engine does with a device's cooperative matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatrixGate {
    /// The device reports none (or the test switch hides them).
    Absent,
    /// Used as reported: the driver and architecture are ones the kernels were tested on.
    Trusted(String),
    /// Used only where the load's check against the host passes (`prefill::check`): the
    /// driver and architecture are not known to compute them right.
    Checked(String),
    /// Not used: why.
    Off(String),
}

impl fmt::Display for MatrixGate {
    /// The reason the log gives.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatrixGate::Absent => f.write_str("no cooperative matrices"),
            MatrixGate::Trusted(reason) | MatrixGate::Checked(reason) => f.write_str(reason),
            MatrixGate::Off(reason) => write!(f, "off: {reason}"),
        }
    }
}

/// The verdict on a device that reports `shapes` cooperative matrix shapes of subgroup scope:
/// llama.cpp's `ggml_vk_khr_cooperative_matrix_support`. A device that reports none is
/// [`MatrixGate::Absent`].
pub(crate) fn matrix_gate(facts: &DeviceFacts, arch: Architecture, shapes: usize) -> MatrixGate {
    if shapes == 0 {
        return MatrixGate::Absent;
    }
    let unknown = || {
        MatrixGate::Checked(format!(
            "{arch} through this driver is not known to compute them right: checked at load \
             against the host"
        ))
    };
    match facts.vendor_id {
        AMD if facts.driver == vk::DriverId::AMD_PROPRIETARY
            || facts.driver == vk::DriverId::AMD_OPEN_SOURCE =>
        {
            if matches!(arch, Architecture::AmdRdna3 | Architecture::AmdRdna4) {
                return unknown();
            }
            let driver = if facts.driver == vk::DriverId::AMD_PROPRIETARY {
                "AMD's proprietary driver"
            } else {
                "AMDVLK"
            };
            MatrixGate::Off(format!(
                "{driver} reports them on every GPU, and the matrix units exist only from RDNA3 \
                 on; this GPU is {arch} ({shapes} shapes reported)"
            ))
        }
        INTEL
            if facts.driver == vk::DriverId::INTEL_PROPRIETARY_WINDOWS
                && arch == Architecture::IntelXe1
                && facts.discrete =>
        {
            MatrixGate::Off(format!(
                "Intel's Windows driver fails with them on Xe1 discrete GPUs (Arc A-series) \
                 ({shapes} shapes reported)"
            ))
        }
        QUALCOMM if arch != Architecture::QualcommAdreno => MatrixGate::Off(format!(
            "only Adreno GPUs with matrix units (VK_QCOM_cooperative_matrix_conversion, Gen 6 \
             and later) run them right and fast; this one is {arch} ({shapes} shapes reported)"
        )),
        NVIDIA if facts.driver == vk::DriverId::NVIDIA_PROPRIETARY => match arch {
            Architecture::NvidiaAfterTuring => MatrixGate::Trusted(
                "NVIDIA's own driver on an architecture after Turing, where the kernels were \
                 tested"
                    .into(),
            ),
            Architecture::NvidiaTuring => MatrixGate::Checked(
                "Turing, whose compiler has miscompiled cooperative matrices (llama.cpp avoids \
                 them in attention there): checked at load against the host"
                    .into(),
            ),
            _ => unknown(),
        },
        _ => unknown(),
    }
}

/// Why the packed integer dot product must not be used, if it must not: Turnip (Mesa) on
/// Adreno 6xx computes it wrong (Mesa work item 17155; llama.cpp `ggml_vk_integer_dot_broken`).
pub(crate) fn integer_dot_broken(facts: &DeviceFacts) -> Option<&'static str> {
    (facts.driver == vk::DriverId::MESA_TURNIP && facts.device_id >> 24 == 6).then_some(
        "Turnip on Adreno 6xx computes the packed 8-bit integer dot product wrong (Mesa work \
         item 17155), and the weight kernels use it",
    )
}

/// Whether the device's fault reports may be read: not on Qualcomm's own driver, whose
/// `vkGetDeviceFaultInfoEXT` crashed on an Adreno 840 (llama.cpp #30649).
pub(crate) fn fault_reports_safe(facts: &DeviceFacts) -> bool {
    facts.driver != vk::DriverId::QUALCOMM_PROPRIETARY
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device with nothing but its vendor and driver.
    fn bare(vendor_id: u32, driver: vk::DriverId) -> DeviceFacts {
        DeviceFacts {
            vendor_id,
            device_id: 0,
            driver,
            discrete: true,
            subgroup_range: None,
            wavefronts_per_simd: None,
            warps_per_sm: None,
            float8: false,
            dot_product: None,
            cooperative_matrix: false,
            qualcomm_conversion: false,
        }
    }

    /// An AMD GPU of the RDNA kind: subgroups of 32 or 64.
    fn rdna(driver: vk::DriverId, wavefronts: u32, float8: bool, mixed: bool) -> DeviceFacts {
        DeviceFacts {
            subgroup_range: Some((32, 64)),
            wavefronts_per_simd: Some(wavefronts),
            float8,
            dot_product: Some(DotFacts { signed: true, mixed }),
            cooperative_matrix: true,
            ..bare(AMD, driver)
        }
    }

    fn intel(driver: vk::DriverId, least: u32, signed: bool, discrete: bool) -> DeviceFacts {
        DeviceFacts {
            discrete,
            subgroup_range: Some((least, 32)),
            dot_product: Some(DotFacts { signed, mixed: signed }),
            cooperative_matrix: true,
            ..bare(INTEL, driver)
        }
    }

    fn nvidia(driver: vk::DriverId, warps: Option<u32>, coop: bool) -> DeviceFacts {
        DeviceFacts {
            subgroup_range: Some((32, 32)),
            warps_per_sm: warps,
            cooperative_matrix: coop,
            ..bare(NVIDIA, driver)
        }
    }

    fn adreno(conversion: bool) -> DeviceFacts {
        DeviceFacts {
            cooperative_matrix: true,
            qualcomm_conversion: conversion,
            ..bare(QUALCOMM, vk::DriverId::QUALCOMM_PROPRIETARY)
        }
    }

    /// One case per row of llama.cpp's `get_device_architecture`.
    #[test]
    fn the_architecture_follows_the_properties_of_the_driver() {
        let amd = vk::DriverId::AMD_OPEN_SOURCE;
        let radv = vk::DriverId::MESA_RADV;
        let cases = [
            // AMD: no subgroup size control means GCN.
            (bare(AMD, amd), Architecture::AmdGcn),
            // With it but without the core properties, nothing is told.
            (DeviceFacts { subgroup_range: Some((32, 64)), ..bare(AMD, amd) }, Architecture::Other),
            // Subgroups of 64 only: GCN.
            (
                DeviceFacts {
                    subgroup_range: Some((64, 64)),
                    wavefronts_per_simd: Some(4),
                    ..bare(AMD, amd)
                },
                Architecture::AmdGcn,
            ),
            // RDNA by its wavefronts, its float8, its mixed dot product, else RDNA2.
            (rdna(radv, 20, false, false), Architecture::AmdRdna1),
            (rdna(radv, 16, true, true), Architecture::AmdRdna4),
            (rdna(radv, 16, false, true), Architecture::AmdRdna3),
            (rdna(radv, 16, false, false), Architecture::AmdRdna2),
            // Another range is not told.
            (
                DeviceFacts { subgroup_range: Some((16, 64)), ..rdna(radv, 16, false, true) },
                Architecture::Other,
            ),
            // Intel: Xe2 by a minimum of 16, Xe1 by 8 and the signed dot product.
            (intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 16, true, false), Architecture::IntelXe2),
            (intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 8, true, false), Architecture::IntelXe1),
            (intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 8, false, false), Architecture::Other),
            (
                DeviceFacts {
                    dot_product: None,
                    ..intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 16, true, false)
                },
                Architecture::Other,
            ),
            (
                DeviceFacts {
                    subgroup_range: None,
                    ..intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 16, true, false)
                },
                Architecture::Other,
            ),
            // NVIDIA: no matrices means before Turing, 32 warps Turing, more warps after it
            // (the RTX 30 and 40 cards have 48); without the SM builtins nothing is told.
            (nvidia(vk::DriverId::NVIDIA_PROPRIETARY, None, false), Architecture::NvidiaPreTuring),
            (nvidia(vk::DriverId::NVIDIA_PROPRIETARY, Some(32), true), Architecture::NvidiaTuring),
            (
                nvidia(vk::DriverId::NVIDIA_PROPRIETARY, Some(48), true),
                Architecture::NvidiaAfterTuring,
            ),
            (nvidia(vk::DriverId::NVIDIA_PROPRIETARY, None, true), Architecture::Other),
            // Qualcomm: matrix units only with the conversion extension.
            (adreno(true), Architecture::QualcommAdreno),
            (adreno(false), Architecture::Other),
            // Any other vendor (Apple's, ARM's, Mesa's lavapipe) is not told.
            (bare(0x10005, vk::DriverId::MESA_LLVMPIPE), Architecture::Other),
        ];
        for (facts, want) in cases {
            assert_eq!(architecture(&facts), want, "{facts:?}");
        }
    }

    /// The same facts as above for the devices of the table in `docs/dev/architecture/vulkan.md`.
    fn gate(facts: DeviceFacts, shapes: usize) -> MatrixGate {
        matrix_gate(&facts, architecture(&facts), shapes)
    }

    /// The verdict "not known to compute them right: checked at load" for an architecture.
    fn checked(arch: &str) -> MatrixGate {
        MatrixGate::Checked(format!(
            "{arch} through this driver is not known to compute them right: checked at load \
             against the host"
        ))
    }

    /// One row of the table in `docs/dev/architecture/vulkan.md` for each device it stands for.
    #[test]
    fn the_gate_table_decides_each_driver_and_architecture() {
        let other = "an architecture its properties do not tell";
        // A device that reports no shape has none, whatever its driver.
        assert_eq!(gate(rdna(vk::DriverId::MESA_RADV, 16, true, true), 0), MatrixGate::Absent);
        // Row 1: the RTX 4070 and 3060 (NVIDIA's driver, 48 warps per SM): trusted.
        assert_eq!(
            gate(nvidia(vk::DriverId::NVIDIA_PROPRIETARY, Some(48), true), 6),
            MatrixGate::Trusted(
                "NVIDIA's own driver on an architecture after Turing, where the kernels were \
                 tested"
                    .into()
            )
        );
        // Row 2: an RTX 2060 (32 warps): checked.
        assert_eq!(
            gate(nvidia(vk::DriverId::NVIDIA_PROPRIETARY, Some(32), true), 6),
            MatrixGate::Checked(
                "Turing, whose compiler has miscompiled cooperative matrices (llama.cpp avoids \
                 them in attention there): checked at load against the host"
                    .into()
            )
        );
        // Row 3: NVK, and NVIDIA's driver without the SM builtins: checked.
        assert_eq!(gate(nvidia(vk::DriverId::MESA_NVK, None, true), 6), checked(other));
        assert_eq!(gate(nvidia(vk::DriverId::NVIDIA_PROPRIETARY, None, true), 6), checked(other));
        // Row 4: AMD's own drivers report matrices on every GPU; the units are from RDNA3.
        assert_eq!(
            gate(rdna(vk::DriverId::AMD_OPEN_SOURCE, 16, false, false), 4),
            MatrixGate::Off(
                "AMDVLK reports them on every GPU, and the matrix units exist only from RDNA3 \
                 on; this GPU is RDNA2 (4 shapes reported)"
                    .into()
            )
        );
        assert_eq!(
            gate(
                DeviceFacts {
                    subgroup_range: Some((64, 64)),
                    wavefronts_per_simd: Some(4),
                    ..bare(AMD, vk::DriverId::AMD_PROPRIETARY)
                },
                2
            ),
            MatrixGate::Off(
                "AMD's proprietary driver reports them on every GPU, and the matrix units \
                 exist only from RDNA3 on; this GPU is GCN (2 shapes reported)"
                    .into()
            )
        );
        // Row 5: from RDNA3 on they are checked.
        assert_eq!(gate(rdna(vk::DriverId::AMD_OPEN_SOURCE, 16, false, true), 4), checked("RDNA3"));
        assert_eq!(gate(rdna(vk::DriverId::AMD_PROPRIETARY, 16, true, true), 4), checked("RDNA4"));
        // Row 6: RADV, whatever the architecture (an RX 9070 XT): checked.
        assert_eq!(gate(rdna(vk::DriverId::MESA_RADV, 16, true, true), 4), checked("RDNA4"));
        assert_eq!(gate(rdna(vk::DriverId::MESA_RADV, 16, false, false), 4), checked("RDNA2"));
        // Row 7: Intel's Windows driver on a discrete Xe1 (Arc A-series): never.
        let windows = vk::DriverId::INTEL_PROPRIETARY_WINDOWS;
        assert_eq!(
            gate(intel(windows, 8, true, true), 3),
            MatrixGate::Off(
                "Intel's Windows driver fails with them on Xe1 discrete GPUs (Arc A-series) \
                 (3 shapes reported)"
                    .into()
            )
        );
        // Row 8: an integrated Xe1 on it, and ANV on Xe2: checked.
        assert_eq!(gate(intel(windows, 8, true, false), 3), checked("Xe1"));
        assert_eq!(
            gate(intel(vk::DriverId::INTEL_OPEN_SOURCE_MESA, 16, true, false), 3),
            checked("Xe2")
        );
        // Rows 9 and 10: Qualcomm without the conversion extension never, with it checked.
        assert_eq!(gate(adreno(true), 2), checked("Adreno with matrix units"));
        assert_eq!(
            gate(adreno(false), 2),
            MatrixGate::Off(
                "only Adreno GPUs with matrix units (VK_QCOM_cooperative_matrix_conversion, \
                 Gen 6 and later) run them right and fast; this one is an architecture its \
                 properties do not tell (2 shapes reported)"
                    .into()
            )
        );
        // Row 11: Mesa's lavapipe and every vendor not named.
        assert_eq!(gate(bare(0x10005, vk::DriverId::MESA_LLVMPIPE), 1), checked(other));
    }

    /// The text the log shows after the shapes.
    #[test]
    fn the_verdicts_read_as_the_log_shows_them() {
        assert_eq!(MatrixGate::Absent.to_string(), "no cooperative matrices");
        assert_eq!(MatrixGate::Trusted("because".into()).to_string(), "because");
        assert_eq!(MatrixGate::Checked("checked".into()).to_string(), "checked");
        assert_eq!(MatrixGate::Off("no".into()).to_string(), "off: no");
    }

    /// A device's fault reports are read on every driver but Qualcomm's own.
    #[test]
    fn fault_reports_are_not_read_on_qualcomms_own_driver() {
        assert!(!fault_reports_safe(&adreno(true)));
        assert!(fault_reports_safe(&nvidia(vk::DriverId::NVIDIA_PROPRIETARY, Some(48), true)));
        assert!(fault_reports_safe(&rdna(vk::DriverId::MESA_RADV, 16, false, true)));
        assert!(fault_reports_safe(&bare(QUALCOMM, vk::DriverId::MESA_TURNIP)));
    }

    /// Turnip computes the packed dot product wrong on Adreno 6xx (the device id's top byte).
    #[test]
    fn the_integer_dot_product_is_refused_on_turnip_before_adreno_7() {
        let turnip =
            |device_id| DeviceFacts { device_id, ..bare(QUALCOMM, vk::DriverId::MESA_TURNIP) };
        assert!(integer_dot_broken(&turnip(0x0603_0500)).is_some());
        assert!(integer_dot_broken(&turnip(0x0703_0002)).is_none());
        let radv = DeviceFacts { device_id: 0x0603_0500, ..bare(AMD, vk::DriverId::MESA_RADV) };
        assert!(integer_dot_broken(&radv).is_none());
    }
}
