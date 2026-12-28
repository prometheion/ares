//! Makes the pipeline of every shader of the crate, one after the other, and prints what the
//! driver's compiler says about each (`ARES_VK_PIPELINE_STATS`: registers, spills, instructions,
//! shared memory). Two uses: which kernels spill registers on a device, and whether a change of
//! the shaders left a device's machine code as it was (compare the output of both builds). It
//! runs nothing on the device.
//!
//! ```sh
//! ARES_VK_PIPELINE_STATS=1 cargo run --release -p ares-vulkan --example vk_pipelines <device> [name part]
//! ```

use std::time::Instant;

use ares_vulkan::{Device, Module, Result};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let ordinal = args.next().and_then(|a| a.parse().ok()).unwrap_or(0);
    let part = args.next().unwrap_or_default();
    ares_vulkan::test_devices()?;
    let device = Device::open(ordinal)?;
    println!("{}", device.info().name);
    let mut paths: Vec<_> = std::fs::read_dir(env!("OUT_DIR"))
        .expect("the folder of the compiled shaders")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "spv"))
        .filter(|path| path.file_stem().is_some_and(|n| n.to_string_lossy().contains(&part)))
        .collect();
    paths.sort();
    for path in paths {
        let name = path.file_stem().expect("a name").to_string_lossy().into_owned();
        let code = std::fs::read(&path).expect("a compiled shader");
        let begun = Instant::now();
        match Module::load(&device, &code).and_then(|module| module.function("main")) {
            Ok(function) => {
                eprintln!("made {name} in {:.1} ms", begun.elapsed().as_secs_f64() * 1e3);
                drop(function);
            }
            Err(e) => eprintln!("made {name}: not here: {e}"),
        }
    }
    Ok(())
}
