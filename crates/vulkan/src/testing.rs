//! What the test binaries share: which devices they open, and the switches that run the kernels
//! in the shapes of other devices on the cards there are.
//!
//! - `ARES_TEST_VULKAN_DEVICE=<text>`: only the devices whose name holds `text` (any case),
//!   for example `llvmpipe` for Mesa's CPU device (lavapipe). With this switch the processor
//!   devices are listed too ([`crate::with_processor_devices`]), which the engine never uses.
//!   Lavapipe runs one subgroup width, a quarter of the bits of its vectors: 8 by default (256
//!   bits), 4 or 16 with `LP_NATIVE_VECTOR_WIDTH=128` or `512`, never 32, so it runs the
//!   first kernels, which take any width, and refuses the others by name, which the tests then
//!   skip. It refuses the sampler too: its workgroups have 32768 bytes of shared memory, less
//!   than the histograms need.
//! - `ARES_TEST_VULKAN_SUBGROUP=<n>`: every pipeline requires subgroups of `n` invocations
//!   ([`crate::require_subgroup_size`]), also on a device that would pick a width per pipeline
//!   and on one whose only width is `n` (32 on NVIDIA: the path of a required width and full
//!   subgroups then runs there); a device that cannot run them in every pipeline is skipped by
//!   name. 16 and 8 on a device that runs them beside 32 (Intel's) are asked of the kernels that
//!   can run them (`shaders/warp.glsl`).
//! - `ARES_TEST_VULKAN_PLAIN=1`: no cooperative matrices ([`crate::without_cooperative_matrices`]).
//! - `ARES_TEST_VULKAN_NO_DOUBLES=1`: no `shaderFloat64` ([`crate::without_doubles`]), so the
//!   sampler computes its doubles in integers.
//! - `ARES_TEST_VULKAN_CHECK_MATRICES=1`: the cooperative matrices of every device are checked
//!   against the host at load ([`crate::check_cooperative_matrices`]), also where the driver
//!   and the architecture are ones the kernels were tested on.

use crate::error::{Error, Result};

/// The ordinals of the devices a test binary opens, after it applied the switches above. Call
/// it before anything else of the crate. Prints why a device is left out; the list is empty
/// when the switches leave none (the tests then skip), and an error when the loader reports
/// no device at all.
pub fn test_devices() -> Result<Vec<u32>> {
    let subgroup = match std::env::var("ARES_TEST_VULKAN_SUBGROUP") {
        Ok(text) => Some(text.parse::<u32>().map_err(|_| {
            Error::invalid("ARES_TEST_VULKAN_SUBGROUP", format!("{text} is not a number"))
        })?),
        Err(_) => None,
    };
    // The switches act on the description of the devices, which is made once: the first call
    // applies them, a later one finds them applied.
    static APPLIED: std::sync::Mutex<bool> = std::sync::Mutex::new(false);
    {
        let mut applied = crate::device::lock(&APPLIED);
        if !*applied {
            if let Some(n) = subgroup {
                crate::require_subgroup_size(n)?;
            }
            if std::env::var_os("ARES_TEST_VULKAN_PLAIN").is_some() {
                crate::without_cooperative_matrices()?;
            }
            if std::env::var_os("ARES_TEST_VULKAN_NO_DOUBLES").is_some() {
                crate::without_doubles()?;
            }
            if std::env::var_os("ARES_TEST_VULKAN_CHECK_MATRICES").is_some() {
                crate::check_cooperative_matrices()?;
            }
            if std::env::var_os("ARES_TEST_VULKAN_DEVICE").is_some() {
                crate::with_processor_devices()?;
            }
            *applied = true;
        }
    }
    let wanted = std::env::var("ARES_TEST_VULKAN_DEVICE").ok().map(|t| t.to_lowercase());
    let all = crate::devices()?;
    if all.is_empty() {
        return Err(Error::invalid("test devices", "the Vulkan loader reports no device"));
    }
    let mut ordinals = Vec::new();
    for info in all {
        if wanted.as_ref().is_some_and(|w| !info.name.to_lowercase().contains(w.as_str())) {
            continue;
        }
        let physical = crate::instance::instance()?.physical.get(info.ordinal as usize);
        let fixed = physical.is_some_and(|physical| physical.width_fixed);
        if let Some(n) = subgroup
            && (info.subgroup_size != n || !fixed)
            && physical.is_none_or(|physical| physical.forced_warp != Some(n))
        {
            eprintln!(
                "skipped on {}: it cannot run subgroups of {n} invocations in every pipeline \
                 (its kernels' width: {}{})",
                info.name,
                info.subgroup_size,
                if fixed { "" } else { ", picked by its compiler per pipeline" }
            );
            continue;
        }
        ordinals.push(info.ordinal);
    }
    Ok(ordinals)
}
