//! What the tensor cores offer through Vulkan on each device: the shapes and element
//! types of `VK_KHR_cooperative_matrix` (what `DeviceInfo::cooperative_matrix` holds), and
//! which of the extensions around it the driver lists. Nothing is allocated on a device.
//!
//! ```sh
//! cargo run --release -p ares-vulkan --example vk_coop_probe
//! ```

use ares_vulkan::devices;
use ash::vk;

fn main() {
    println!("== through ares-vulkan (VK_KHR_cooperative_matrix, subgroup scope)");
    for info in devices().expect("devices") {
        println!("{} (subgroup {}):", info.name, info.subgroup_size);
        if info.cooperative_matrix.is_empty() {
            println!("  none");
        }
        for c in &info.cooperative_matrix {
            println!(
                "  {:>2}x{:>2}x{:>2}  A {:?}  B {:?}  C {:?}  result {:?}{}",
                c.m,
                c.n,
                c.k,
                c.a,
                c.b,
                c.c,
                c.result,
                if c.saturating { "  saturating" } else { "" }
            );
        }
    }

    // SAFETY: loading the Vulkan loader, as the crate does.
    let entry = unsafe { ash::Entry::load() }.expect("the Vulkan loader");
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    // SAFETY: a plain instance without layers or extensions.
    let instance = unsafe {
        entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
    }
    .expect("instance");
    // SAFETY: the instance is alive.
    let physical = unsafe { instance.enumerate_physical_devices() }.expect("devices");
    println!("\n== asked of the driver directly");
    for pd in physical {
        // SAFETY: as above.
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.device_type == vk::PhysicalDeviceType::CPU {
            continue;
        }
        let name = props.device_name_as_c_str().unwrap().to_string_lossy().into_owned();
        // SAFETY: as above.
        let extensions = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap();
        let has = |wanted: &str| {
            extensions
                .iter()
                .filter_map(|e| e.extension_name_as_c_str().ok())
                .any(|n| n.to_str() == Ok(wanted))
        };
        println!("{name}");
        for ext in [
            "VK_KHR_cooperative_matrix",
            "VK_KHR_shader_integer_dot_product",
            "VK_EXT_shader_float8",
        ] {
            println!("  {ext}: {}", if has(ext) { "yes" } else { "no" });
        }
    }
    // SAFETY: nothing was created from the instance.
    unsafe { instance.destroy_instance(None) };
}
