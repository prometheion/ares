//! AMD's kernels take the launches the host sends.
//!
//! The host launches both vendors' kernels with the same code, and what it sends is tested on
//! NVIDIA's cards. So the machine code for AMD must have the same kernels with the same
//! parameters: this reads both out of a build that has both, module by module and target by
//! target. Nothing opens a device. A build without the compiler of one of the vendors, or a
//! machine without the tools that read their machine code, skips it and says so.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use ares_cuda::{BUILT_CLASSES, BUILT_GFX};

/// What `build.rs` wrote: `<module>.fatbin` and `<module>.hipfb`.
const OUT: &str = env!("OUT_DIR");

/// A kernel's parameters: offset and size of each, in order.
type Parameters = Vec<(usize, usize)>;

/// The kernels of NVIDIA's modules that AMD's do not have and the host does not ask an AMD card
/// for: the prompt kernels with f16 sums (it takes those with f32 sums, which cost AMD's matrix
/// cores nothing: `Prefill::load_type`, `Layouts::load`), the two that measure what f32 sums
/// cost, the mixers' read on the tensor cores, whose blocks wait for each other
/// (`Q4Kernels::load_tiles`), and the block scores of many rows on them (`kernels/q4_scores.cuh`).
fn left_out(name: &str) -> bool {
    let shape = name.strip_prefix("ares_mmr_r").and_then(|rest| rest.split('_').next());
    name.starts_with("ares_mm_h")
        || shape.is_some_and(|shape| shape.ends_with('h'))
        || name.starts_with("ares_probe_mma_")
        || name.starts_with("ares_q4_read_tiles")
        || name.starts_with("ares_q4_read_rows_tiles")
        || name.starts_with("ares_q4_tile_scores")
}

/// The first of `places` that is a file, or `name` where the shell finds it.
fn tool(name: &str, places: Vec<PathBuf>) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut all = places.into_iter().chain(std::env::split_paths(&path)).map(|dir| dir.join(name));
    all.find(|file| file.is_file())
}

/// A tool of the LLVM that compiled AMD's kernels, as `build.rs` looks for the compiler.
fn llvm_tool(name: &str) -> Option<PathBuf> {
    let rocm = PathBuf::from(std::env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let beside = std::env::var_os("HIPCXX").map(PathBuf::from);
    let mut places: Vec<PathBuf> =
        beside.iter().filter_map(|file| Some(file.parent()?.to_owned())).collect();
    places.extend([rocm.join("lib/llvm/bin"), rocm.join("llvm/bin")]);
    tool(name, places)
}

fn cuda_tool(name: &str) -> Option<PathBuf> {
    let homes = ["CUDA_PATH", "CUDA_HOME"].into_iter().filter_map(std::env::var_os);
    let mut places: Vec<PathBuf> = homes.map(|home| Path::new(&home).join("bin")).collect();
    places.extend(["/opt/cuda/bin", "/usr/local/cuda/bin"].map(PathBuf::from));
    tool(name, places)
}

fn output(command: &mut Command) -> String {
    let done = command.output().unwrap_or_else(|e| panic!("{command:?}: {e}"));
    assert!(done.status.success(), "{command:?}: {}", String::from_utf8_lossy(&done.stderr));
    String::from_utf8_lossy(&done.stdout).into_owned()
}

/// The number behind `name` in a line of `cuobjdump`'s: `Offset  : 0x38`.
fn field(line: &str, name: &str) -> Option<usize> {
    let rest = line.split_once(name)?.1.trim_start().strip_prefix(':')?;
    let digits = rest.split_whitespace().next()?.trim_start_matches("0x");
    usize::from_str_radix(digits, 16).ok()
}

/// The kernels of the first class in what `cuobjdump -elf` prints.
fn cuda_kernels(text: &str) -> BTreeMap<String, Parameters> {
    let mut kernels: BTreeMap<String, BTreeMap<usize, (usize, usize)>> = BTreeMap::new();
    let mut kernel = None;
    for line in text.lines() {
        if let Some(name) = line.strip_prefix(".nv.info.") {
            if kernels.contains_key(name) {
                break; // The same module for the next class.
            }
            kernels.insert(name.to_owned(), BTreeMap::new());
            kernel = Some(name.to_owned());
        } else if let (Some(name), Some(ordinal)) = (&kernel, field(line, "Ordinal")) {
            let at = (field(line, "Offset").unwrap(), field(line, "Size").unwrap());
            kernels.get_mut(name).unwrap().insert(ordinal, at);
        }
    }
    kernels.into_iter().map(|(name, all)| (name, all.into_values().collect())).collect()
}

/// The kernels in a code object's metadata as `llvm-readelf --notes` prints it, with the
/// arguments the runtime adds behind the kernel's own (`hidden_*`) left out.
fn hip_kernels(text: &str) -> BTreeMap<String, Parameters> {
    let mut kernels = BTreeMap::new();
    let (mut parameters, mut at) = (Vec::new(), (0, 0));
    for line in text.lines() {
        let line = line.trim_start().trim_start_matches("- ").trim_start();
        let Some((key, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        match key {
            ".args" => parameters = Vec::new(),
            ".offset" => at.0 = value.parse().unwrap(),
            ".size" => at.1 = value.parse().unwrap(),
            ".value_kind" if !value.starts_with("hidden_") => parameters.push(at),
            // An argument's name and a kernel's are the same key; the kernel's is no parameter's.
            ".symbol" => {
                let name = value.trim_matches('\'').trim_end_matches(".kd").to_owned();
                kernels.insert(name, std::mem::take(&mut parameters));
            }
            _ => {}
        }
    }
    kernels
}

#[test]
fn amds_kernels_take_the_parameters_the_host_sends() {
    if BUILT_CLASSES.is_empty() || BUILT_GFX.is_empty() {
        eprintln!("skipped: this build has not the kernels of both vendors");
        return;
    }
    let (Some(cuobjdump), Some(bundler), Some(readelf)) =
        (cuda_tool("cuobjdump"), llvm_tool("clang-offload-bundler"), llvm_tool("llvm-readelf"))
    else {
        eprintln!("skipped: no cuobjdump, clang-offload-bundler or llvm-readelf");
        return;
    };
    let mut modules: Vec<String> = std::fs::read_dir(OUT)
        .unwrap()
        .filter_map(|entry| {
            Some(entry.unwrap().file_name().to_str()?.strip_suffix(".hipfb")?.into())
        })
        // Two modules hold nothing for AMD: the FP4 products are class 12.0's alone, and the
        // gang kernels' blocks wait for each other (`GangKernels::load`).
        .filter(|module: &String| !["fp4", "prefill_gang"].contains(&module.as_str()))
        .collect();
    modules.sort();
    let (mut compared, mut wrong) = (0, Vec::new());
    for module in &modules {
        let theirs = Path::new(OUT).join(format!("{module}.fatbin"));
        let cuda = cuda_kernels(&output(Command::new(&cuobjdump).arg("-elf").arg(&theirs)));
        assert!(!cuda.is_empty(), "no kernel read from {}", theirs.display());
        for target in BUILT_GFX {
            let object = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{module}.{target}"));
            output(
                Command::new(&bundler)
                    .args(["--unbundle", "--type=o"])
                    .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{target}"))
                    .arg(format!("--input={OUT}/{module}.hipfb"))
                    .arg(format!("--output={}", object.display())),
            );
            let hip = hip_kernels(&output(Command::new(&readelf).arg("--notes").arg(&object)));
            std::fs::remove_file(&object).unwrap();
            let names: BTreeSet<&String> = cuda.keys().chain(hip.keys()).collect();
            for name in names {
                match (cuda.get(name), hip.get(name)) {
                    (Some(_), None) if left_out(name) => {}
                    (Some(a), Some(b)) if a == b => compared += 1,
                    (a, b) => wrong.push(format!(
                        "{module}.cu {name}: NVIDIA's takes {a:?}, {target}'s {b:?} (offset, size)"
                    )),
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    println!("{compared} kernels in {} modules for {BUILT_GFX:?}", modules.len());
}
