//! Times the Vulkan kernels of the mixture models (`qwen4exp`) on each device, next to CUDA's
//! where the same GPU has both, with the same inputs and the same method on both backends: a
//! launch (or the launches of one entry point) enqueued 200 times after 20 to warm up, the mean
//! time of one from the wall clock to the end of the stream. The shapes are Qwen3.8-Flash-Next's
//! (width 2560, four streams, 512 experts of 640 with ten picks, gate and up IQ2_XXS and down Q2_0
//! as in its IQ2_XS file; the indexer's 4 heads of 128, blocks of 4, a budget of 2048 cells).
//! CUDA runs its decode kernels of the experts in their first forms, as a shape that was not
//! measured does (the engine measures the others at load).
//!
//! ```sh
//! quiet.sh exclusive flock <lock> cargo run --release -p ares-gpu --example vk_mixture_bench -- [--device N] [--no-cuda]
//! ```

mod vulkan {
    pub use ares_vulkan::{
        AttnRow, Device, DeviceBuffer, ExpertKernels, ExpertShape, IndexerShape, Kernels,
        KeyFormat, Q4Kernels, Result, SelectionRule, Stream,
    };

    fn open(ordinal: u32) -> Result<Device> {
        Device::open(ordinal)
    }

    fn new_stream(device: &Device) -> Result<Stream> {
        Stream::new(device)
    }

    include!("core.rs");
}

mod cuda {
    pub use ares_cuda::{
        AttnRow, Device, DeviceBuffer, ExpertKernels, ExpertShape, IndexerShape, Kernels,
        KeyFormat, Q4Kernels, Result, SelectionRule, Stream, Wait,
    };

    fn open(ordinal: u32) -> Result<Device> {
        Device::open(ordinal, Wait::Block)
    }

    fn new_stream(device: &Device) -> Result<Stream> {
        Stream::new(device, 0)
    }

    include!("core.rs");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg =
        |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let only = arg("--device").map(|d| d.parse::<u32>().unwrap());
    let with_cuda = !args.iter().any(|a| a == "--no-cuda");
    let cuda_devices = if with_cuda { ares_cuda::devices().ok() } else { None };
    let wanted = ares_vulkan::test_devices().expect("the Vulkan loader");
    for info in ares_vulkan::devices()
        .expect("the Vulkan loader")
        .into_iter()
        .filter(|i| wanted.contains(&i.ordinal))
    {
        if only.is_some_and(|d| d != info.ordinal) {
            continue;
        }
        let twin = cuda_devices.as_ref().and_then(|d| d.iter().find(|c| c.uuid == info.uuid));
        println!("\n## {}\n", info.name);
        println!("| kernel | Vulkan us | CUDA us | Vulkan / CUDA |");
        println!("| --- | ---: | ---: | ---: |");
        let v = vulkan::times(info.ordinal).expect("Vulkan");
        let c = twin.map(|c| cuda::times(c.ordinal).expect("CUDA"));
        for (i, (name, vt)) in v.iter().enumerate() {
            let (cu, ratio) = match &c {
                Some(c) => (format!("{:.1}", c[i].1), format!("{:.2}", vt / c[i].1)),
                None => ("-".into(), "-".into()),
            };
            println!("| {name} | {vt:.1} | {cu} | {ratio} |");
        }
    }
}
