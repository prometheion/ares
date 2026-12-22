//! Compiles the CUDA kernels into fat binaries that the crate embeds.
//!
//! The engine talks to the driver API only (`libcuda.so`, loaded at run
//! time), so the CUDA toolkit is needed to build but not to run. `nvcc`
//! produces machine code for the GPU classes the engine was tested on and for
//! nothing else: no PTX, so no other GPU compiles the kernels on its first
//! load and runs code nobody ran. The crate refuses a device of any other
//! class when it opens it (`ares_cuda::BUILT_CLASSES`); such GPUs are to run
//! through the Vulkan backend.
//!
//! The kernels are in several modules, each a fat binary of its own so that
//! they compile side by side: `kernels/module.cu` (the small kernels and the
//! decode weight kernels), `kernels/prefill.cu` and `prefill_more.cu` (the
//! tensor-core weight kernels), the many-row expert kernels
//! (`kernels/expertrows.cu` and `expertrows_{k,i,l,f}.cu`), the image tower's
//! module (`kernels/tower.cu`) and the others below. Every module is built for
//! the same classes.
//!
//! Environment:
//! - `NVCC`: path of the compiler (default: `$CUDA_PATH/bin/nvcc`,
//!   `$CUDA_HOME/bin/nvcc`, `nvcc` on `PATH`, `/opt/cuda/bin/nvcc`,
//!   `/usr/local/cuda/bin/nvcc`).
//! - `ARES_CUDA_ARCHS`: comma-separated compute capabilities to build
//!   machine code for, for example `89` (default: `DEFAULT`). A
//!   developer names a class here to build it on purpose: every named class is
//!   built, the build says which of them are untested, and a class the toolkit
//!   does not list, or one below Turing (`TURING`), is an error. Turing (`75`)
//!   builds its own paths of the kernels (`kernels/turing.cuh`).
//! - `ARES_CUDA_TURING_PATHS`: `1` builds every class with the Turing paths of
//!   the kernels, the source and macros the sm_75 build takes, and the crate
//!   makes the choices it makes for a Turing card (`ares_cuda::TURING_PATHS`):
//!   a test build that runs the Turing paths on a newer card against the
//!   reference. Unset or `0` builds each class with its own paths.
//!
//! A build needs a driver of the toolkit's major CUDA version or newer, and of 13 at least
//! (`ares_cuda::DRIVER_NEEDED`): machine code of toolkit 13.x runs on every 13.x driver. A driver
//! that is older is named when the crate loads it (`ares_cuda::Error::DriverTooOld`).
//!
//! Without the toolkit (no `nvcc` found, and neither `NVCC` nor `ARES_CUDA_ARCHS` set) the
//! crate builds without kernels, for a machine whose GPUs all run through the Vulkan backend:
//! it is built for no GPU class, so it refuses every CUDA device by name
//! (`ares_cuda::BUILT_CLASSES` is empty), and the build says so in a warning.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The compute capabilities built without `ARES_CUDA_ARCHS`: the tested ones and
/// Turing (75: RTX 20 and GTX 16), whose GPU suite no Turing card has run yet (#26).
const DEFAULT: &[u32] = &[75, 86, 89, 120];

/// The compute capabilities the engine was run and tuned on: 86 is Ampere
/// (RTX 30), 89 is Ada (RTX 40), 120 is Blackwell (RTX 50, tested on an
/// RTX 5060 Ti). Machine code runs only on
/// the class it was built for here: the crate refuses a device whose compute
/// capability is not one of the built classes exactly, so 8.7 (Jetson Orin),
/// which could run 8.6 code, is refused too.
const TESTED: &[u32] = &[86, 89, 120];

/// The major CUDA version of the driver API the crate binds (`src/sys.rs` follows `cuda.h` of
/// CUDA 13): a driver must implement at least this, also in a build without kernels.
const API_MAJOR: u32 = 13;

/// The lowest compute capability the kernels compile for: Turing, whose paths stand in
/// for what the kernels use of Ampere (`cp.async`, the `mma` shapes m16n8k16 and
/// m16n8k32, TF32, `mbarrier`; `kernels/turing.cuh`). Below it there is no `ldmatrix`
/// and no `mma` of f16 with 16 rows.
const TURING: u32 = 75;

/// The kernels' modules: each source and the fat binary it becomes.
const MODULES: &[(&str, &str)] = &[
    ("module.cu", "kernels.fatbin"),
    ("prefill.cu", "prefill.fatbin"),
    ("prefill_more.cu", "prefill_more.fatbin"),
    ("layers.cu", "layers.fatbin"),
    ("attention.cu", "attention.fatbin"),
    ("experts.cu", "experts.fatbin"),
    ("expertrows.cu", "expertrows.fatbin"),
    ("expertrows_k.cu", "expertrows_k.fatbin"),
    ("expertrows_i.cu", "expertrows_i.fatbin"),
    ("expertrows_l.cu", "expertrows_l.fatbin"),
    ("expertrows_f.cu", "expertrows_f.fatbin"),
    ("q4.cu", "q4.fatbin"),
    ("q4_reads.cu", "q4_reads.fatbin"),
    ("q4_read_one.cu", "q4_read_one.fatbin"),
    ("mmv_exact.cu", "mmv_exact.fatbin"),
    ("mmvq_two.cu", "mmvq_two.fatbin"),
    ("tower.cu", "tower.fatbin"),
    ("sampler.cu", "sampler.fatbin"),
    ("dflash.cu", "dflash.fatbin"),
    ("ds4.cu", "ds4.fatbin"),
    ("lora.cu", "lora.fatbin"),
];

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=ARES_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=ARES_CUDA_TURING_PATHS");
    println!("cargo:rustc-check-cfg=cfg(ares_turing_paths)");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let turing_paths = turing_paths();
    let Some(nvcc) = find_nvcc() else {
        for (var, named) in [
            ("ARES_CUDA_ARCHS", env::var_os("ARES_CUDA_ARCHS").is_some()),
            ("ARES_CUDA_TURING_PATHS", turing_paths),
        ] {
            if named {
                panic!(
                    "{var} asks for CUDA kernels and nvcc was not found. The CUDA toolkit (13.0 \
                     or newer) is needed to build the kernels; set NVCC to the compiler or \
                     CUDA_PATH to the toolkit."
                );
            }
        }
        without_kernels(&out_dir);
        return;
    };
    if turing_paths {
        println!("cargo:rustc-cfg=ares_turing_paths");
        println!(
            "cargo:warning=ARES_CUDA_TURING_PATHS=1: every class is built with the Turing paths of \
             the kernels, a test build"
        );
    }

    // Machine code of toolkit X.Y runs on a driver of any X.Z (CUDA's minor version
    // compatibility; there is no PTX to compile at run time), so the driver needs the
    // toolkit's major version and the API's.
    let toolkit = toolkit_major(&nvcc);
    fs::write(out_dir.join("driver_needed.rs"), format!("{}\n", toolkit.max(API_MAJOR)))
        .expect("write driver_needed.rs");

    let archs = classes(&nvcc);
    // The classes the crate runs, for `ares_cuda::BUILT_CLASSES`.
    let list: Vec<String> =
        archs.iter().map(|arch| format!("({}, {})", arch / 10, arch % 10)).collect();
    fs::write(out_dir.join("classes.rs"), format!("&[{}]\n", list.join(", ")))
        .expect("write classes.rs");

    // The modules build side by side: each nvcc run is single-threaded.
    let children: Vec<_> = MODULES
        .iter()
        .map(|(source, fatbin)| {
            let mut cmd = Command::new(&nvcc);
            cmd.args(["-fatbin", "-O3", "-std=c++17", "--no-exceptions"]);
            cmd.arg("-I").arg("kernels");
            for arch in &archs {
                cmd.arg("-gencode").arg(format!("arch=compute_{arch},code=sm_{arch}"));
            }
            if turing_paths {
                cmd.arg("-DARES_TURING_PATHS");
            }
            cmd.arg("-o").arg(out_dir.join(fatbin)).arg(Path::new("kernels").join(source));
            let child = cmd
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
            (*source, child)
        })
        .collect();
    for (source, child) in children {
        let output = child.wait_with_output().expect("nvcc");
        if !output.status.success() {
            panic!(
                "nvcc failed on {source} ({}):\n{}{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}

/// Whether `ARES_CUDA_TURING_PATHS` asks for the Turing paths on every class: `1`, or unset
/// or `0` for each class's own.
fn turing_paths() -> bool {
    match env::var("ARES_CUDA_TURING_PATHS").ok().as_deref() {
        None | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!("ARES_CUDA_TURING_PATHS: '{other}' is not 0 or 1"),
    }
}

/// The compute capabilities to build: `DEFAULT`, or what `ARES_CUDA_ARCHS`
/// names. Each must be one the toolkit lists and at least `TURING`; each
/// named class that is not tested gets a build warning.
fn classes(nvcc: &Path) -> Vec<u32> {
    let named = env::var("ARES_CUDA_ARCHS").ok();
    let mut archs: Vec<u32> = match &named {
        Some(list) => list
            .split(',')
            .map(|a| {
                a.trim().parse().unwrap_or_else(|_| panic!("ARES_CUDA_ARCHS: bad entry '{a}'"))
            })
            .collect(),
        None => DEFAULT.to_vec(),
    };
    archs.sort_unstable();
    archs.dedup();
    if archs.is_empty() {
        panic!("ARES_CUDA_ARCHS names no compute capability");
    }
    let supported = supported_archs(nvcc);
    let class_of = |arch: u32| format!("{}.{}", arch / 10, arch % 10);
    let tested: Vec<String> = TESTED.iter().map(|arch| class_of(*arch)).collect();
    for arch in &archs {
        let class = class_of(*arch);
        if *arch < TURING {
            panic!(
                "ARES_CUDA_ARCHS names {arch}: the kernels need Turing (7.5) or newer; compute \
                 capability {class} is to run through the Vulkan backend"
            );
        }
        if !supported.contains(arch) {
            let listed: Vec<String> = supported.iter().map(|arch| class_of(*arch)).collect();
            panic!(
                "{} does not build for compute capability {class}; it lists {}",
                nvcc.display(),
                listed.join(", ")
            );
        }
        if named.is_some() && !TESTED.contains(arch) {
            println!(
                "cargo:warning=building compute capability {class} as ARES_CUDA_ARCHS names it: \
                 it is untested (the engine was tested on {})",
                tested.join(", ")
            );
        }
    }
    archs
}

/// The crate without kernels: no GPU class built, an empty image per module (no device opens,
/// so none is loaded). Cargo runs this again when a compiler appears where the search looks.
fn without_kernels(out_dir: &Path) {
    println!(
        "cargo:warning=nvcc was not found: ares-cuda is built without kernels and refuses every \
         CUDA device (the GPUs of this build run through the Vulkan backend); set NVCC or \
         CUDA_PATH to build the CUDA kernels"
    );
    println!("cargo:rerun-if-env-changed=PATH");
    for path in ["/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"] {
        println!("cargo:rerun-if-changed={path}");
    }
    fs::write(out_dir.join("classes.rs"), "&[]\n").expect("write classes.rs");
    fs::write(out_dir.join("driver_needed.rs"), format!("{API_MAJOR}\n"))
        .expect("write driver_needed.rs");
    for (_, fatbin) in MODULES {
        fs::write(out_dir.join(fatbin), []).expect("write an empty module");
    }
}

fn find_nvcc() -> Option<PathBuf> {
    if let Some(path) = env::var_os("NVCC") {
        return Some(PathBuf::from(path));
    }
    let mut candidates = Vec::new();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(root) = env::var_os(var) {
            candidates.push(Path::new(&root).join("bin/nvcc"));
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        candidates.extend(env::split_paths(&paths).map(|dir| dir.join("nvcc")));
    }
    candidates.push(PathBuf::from("/opt/cuda/bin/nvcc"));
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    candidates.into_iter().find(|path| path.is_file())
}

/// The major version of the toolkit `nvcc --version` names (`Cuda compilation tools, release
/// 13.5, V13.5.79` -> 13).
fn toolkit_major(nvcc: &Path) -> u32 {
    let output = Command::new(nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
    let text = String::from_utf8_lossy(&output.stdout);
    text.split_once("release ")
        .and_then(|(_, rest)| rest.split(['.', ',']).next()?.trim().parse().ok())
        .unwrap_or_else(|| {
            panic!("{} --version names no release ('release X.Y'):\n{text}", nvcc.display())
        })
}

/// The compute capabilities `nvcc --list-gpu-arch` reports (`compute_86` -> 86).
fn supported_archs(nvcc: &Path) -> Vec<u32> {
    let output = Command::new(nvcc)
        .arg("--list-gpu-arch")
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .filter_map(|line| line.strip_prefix("compute_")?.parse().ok())
        .collect()
}
