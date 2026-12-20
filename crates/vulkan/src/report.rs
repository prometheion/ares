//! What a device tells about itself beyond [`DeviceInfo`](crate::DeviceInfo), for a report of
//! the machine (the server's self-check, `docs/user/self-check.md`): its driver by name, the
//! widths of subgroups it can run, its float features, and what of the engine cannot run on it
//! and why. Reading it opens nothing.

use ash::vk;

use crate::Result;
use crate::fault::text;
use crate::gate::MatrixGate;
use crate::instance::instance;

/// The facts of one device for a report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReport {
    /// The driver's name and its own description of its version
    /// (`VkPhysicalDeviceDriverProperties`): `NVIDIA` and `580.95.05`, `radv` and `Mesa 25.2.4`.
    pub driver_name: String,
    pub driver_info: String,
    /// The subgroup width the kernels see, and the range a pipeline may require
    /// (`VK_EXT_subgroup_size_control`), when the device has one.
    pub subgroup_size: u32,
    pub subgroup_range: Option<(u32, u32)>,
    /// The width the engine's pipelines require, when one is required: where the device's own
    /// is not 32 or a multiple, or where its compiler would pick one per pipeline.
    pub required_subgroup: Option<u32>,
    /// Whether the tile kernels (cooperative matrices, written for exactly 32) require 32 apart
    /// from the other pipelines.
    pub tiles_at_32: bool,
    /// `shaderFloat16`, `shaderFloat64`.
    pub shader_float16: bool,
    pub shader_float64: bool,
    /// The cooperative matrix shapes the engine uses, `16x16x16 f16*f16+f32`; none where the
    /// gate keeps the device's matrices off ([`MatrixGate::Off`]).
    pub cooperative_matrix: Vec<String>,
    /// What the engine does with the device's cooperative matrices, and why: decided from its
    /// driver and architecture, never its name.
    pub matrix_gate: MatrixGate,
    /// Whether the device is opened with `VK_EXT_device_fault`, so that a lost device's error
    /// carries what the driver reports of the fault.
    pub device_faults: bool,
    /// Why the engine cannot use the device at all, and why its weight kernels, its attention
    /// kernels and its sampler cannot run there; `None` where they can.
    pub unusable: Option<String>,
    pub quantized_unsupported: Option<String>,
    pub attention_unsupported: Option<String>,
    pub sampler_unsupported: Option<String>,
}

/// The report of every device [`devices`](crate::devices) lists, in its order.
pub fn device_reports() -> Result<Vec<DeviceReport>> {
    let instance = instance()?;
    Ok(instance
        .physical
        .iter()
        .map(|physical| {
            let has = |name: &std::ffi::CStr| {
                physical.extensions.iter().any(|e| *e == name.to_string_lossy())
            };
            let size_control = has(ash::ext::subgroup_size_control::NAME);
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut range = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            {
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                if size_control {
                    props = props.push_next(&mut range);
                }
                let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
                // SAFETY: the instance asks for Vulkan 1.2, which defines the driver
                // properties and the 1.2 features; the size control one is chained only
                // where its extension is listed.
                unsafe {
                    instance.raw.get_physical_device_properties2(physical.raw, &mut props);
                    instance.raw.get_physical_device_features2(physical.raw, &mut features);
                }
            }
            let info = &physical.info;
            DeviceReport {
                driver_name: text(&driver.driver_name),
                driver_info: text(&driver.driver_info),
                subgroup_size: info.subgroup_size,
                subgroup_range: size_control
                    .then_some((range.min_subgroup_size, range.max_subgroup_size)),
                required_subgroup: physical.required_subgroup,
                tiles_at_32: physical.runs_32 && physical.tiles_require_32(),
                shader_float16: v12.shader_float16 == vk::TRUE,
                shader_float64: physical.shader_float64,
                cooperative_matrix: info
                    .cooperative_matrix
                    .iter()
                    .map(|m| {
                        format!(
                            "{}x{}x{} {:?}*{:?}+{:?}={:?}",
                            m.m, m.n, m.k, m.a, m.b, m.c, m.result
                        )
                    })
                    .collect(),
                matrix_gate: physical.matrix_gate.clone(),
                device_faults: physical.device_fault,
                unusable: physical.unusable.clone(),
                quantized_unsupported: physical.quantized_unsupported.clone(),
                attention_unsupported: physical.attention_unsupported.clone(),
                sampler_unsupported: physical.sampler_unsupported.clone(),
            }
        })
        .collect())
}
