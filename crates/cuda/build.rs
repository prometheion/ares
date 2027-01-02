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
//! decode weight kernels), `kernels/prefill.cu`, `prefill_more.cu` and `prefill_gang.cu`
//! (the tensor-core weight kernels), the many-row expert kernels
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
//! **AMD.** The same sources are compiled for AMD's cards with ROCm's clang, through
//! `kernels/hip/compat.cuh`, where that compiler is found: one bundle per module with machine code
//! for each target (`ares_cuda::BUILT_GFX`). A build for NVIDIA or Vulkan needs none of it. Without
//! the compiler, or where it cannot build them (no HIP headers or device libraries beside it, or a
//! ROCm too old), the bundles are empty, a warning says why, and AMD cards are refused through
//! HIP by name. Only a build that asked for them by `ARES_HIP_ARCHS` or `HIPCXX` fails then. HIP's
//! library is loaded at run time as CUDA's is.
//! - `HIPCXX`: path of the clang to compile with (default: `$ROCM_PATH/lib/llvm/bin/clang++`,
//!   `$ROCM_PATH/llvm/bin/clang++`). An upstream clang with the AMDGPU target does too.
//! - `ROCM_PATH`: ROCm's directory, for its headers and device libraries (default `/opt/rocm`).
//! - `ARES_HIP_ARCHS`: comma-separated targets, for example `gfx1201` (default: `HIP_DEFAULT`);
//!   `none` builds none although the compiler is there.
//! - `ARES_HIP_PLAIN`: `1` builds every product of the AMD kernels without the matrix cores, as
//!   RDNA 2 takes it (`kernels/hip/compat.cuh`): a test build, slow, to hold the two against each
//!   other. Unset or `0`: the matrix cores where a card has them.
//!
//! Without the toolkit (no `nvcc` found, and neither `NVCC` nor `ARES_CUDA_ARCHS` set) the
//! crate builds without kernels, for a machine whose GPUs all run through the Vulkan backend:
//! it is built for no GPU class, so it refuses every CUDA device by name
//! (`ares_cuda::BUILT_CLASSES` is empty), and the build says so in a warning.

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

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

/// The AMD targets built without `ARES_HIP_ARCHS`: a generic one for each generation the kernels
/// are written for (`ARES_GFX` in `kernels/hip/compat.cuh`), RDNA 2, RDNA 3 with 3.5, and RDNA 4.
/// Only the RDNA 4 one has run on a card (#514).
const HIP_DEFAULT: &[&str] = &["gfx10-3-generic", "gfx11-generic", "gfx12-generic"];

/// The kernels' modules: `kernels/<name>.cu`, which becomes `<name>.fatbin` for NVIDIA's cards and
/// `<name>.hipfb` for AMD's (`image!` in `src/module.rs`).
const MODULES: &[&str] = &[
    "module",
    "prefill",
    "prefill_more",
    "prefill_gang",
    "layers",
    "attention",
    "experts",
    "expertrows",
    "expertrows_k",
    "expertrows_i",
    "expertrows_l",
    "expertrows_f",
    "expertrows_t1",
    "expertrows_t2",
    "expertrows_t3",
    "expertrows_t4",
    "q4",
    "q4_reads",
    "q4_read_one",
    "q4_wide",
    "q4_prompt",
    "q4_read_tiles",
    "mmv_exact",
    "mmvq_two",
    "mmvq_wide",
    "mm_stream",
    "tower",
    "sampler",
    "dflash",
    "lora",
    FP4,
];

/// The modules that AMD's cards have no form of: their images are empty there.
const NVIDIA_ONLY: &[&str] = &[
    FP4,
    "expertrows_t1",
    "expertrows_t2",
    "expertrows_t3",
    "expertrows_t4",
    "mmvq_wide",
    "mm_stream",
];

/// The module of the FP4 products, whose instruction only the machine code of [`FP4_CODE`] can
/// hold: it is built for that alone, and is empty in a build without the class.
const FP4: &str = "fp4";
const FP4_CLASS: u32 = 120;
const FP4_CODE: &str = "120a";

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=ARES_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=ARES_CUDA_TURING_PATHS");
    for var in ["HIPCXX", "ROCM_PATH", "ARES_HIP_ARCHS", "ARES_HIP_PLAIN"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rustc-check-cfg=cfg(ares_turing_paths)");

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    hip_modules(&out_dir);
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
        .filter(|module| {
            let built = **module != FP4 || archs.contains(&FP4_CLASS);
            if !built {
                fs::write(out_dir.join("fp4.fatbin"), []).expect("write an empty module");
            }
            built
        })
        .map(|module| {
            let mut cmd = Command::new(&nvcc);
            cmd.args(["-fatbin", "-O3", "-std=c++17", "--no-exceptions"]);
            cmd.arg("-I").arg("kernels");
            let codes: Vec<String> = match *module {
                FP4 => vec![FP4_CODE.to_owned()],
                _ => archs.iter().map(u32::to_string).collect(),
            };
            for code in codes {
                cmd.arg("-gencode").arg(format!("arch=compute_{code},code=sm_{code}"));
            }
            if turing_paths {
                cmd.arg("-DARES_TURING_PATHS");
            }
            cmd.arg("-o").arg(out_dir.join(format!("{module}.fatbin"))).arg(source(module));
            (*module, start(cmd))
        })
        .collect();
    for (module, child) in children {
        finish("nvcc", module, child).unwrap_or_else(|error| panic!("{error}"));
    }
}

/// The source of a module.
fn source(module: &str) -> PathBuf {
    Path::new("kernels").join(format!("{module}.cu"))
}

/// Starts a compiler, its output kept for [`finish`].
fn start(mut cmd: Command) -> Child {
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", cmd.get_program().to_string_lossy()))
}

/// Waits for the compiler of `module`: an error with its output when it failed.
fn finish(compiler: &str, module: &str, child: Child) -> Result<(), String> {
    let output = child.wait_with_output().expect("the compiler");
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "{compiler} failed on {module}.cu ({}):\n{}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// The modules for AMD's cards, and the targets built (`gfx.rs`): empty bundles where there is no
/// compiler for them, `ARES_HIP_ARCHS` is `none`, or the compiler fails and nobody asked for them:
/// a build for NVIDIA or Vulkan does not end over a ROCm that happens to be on the machine.
fn hip_modules(out_dir: &Path) {
    let named = env::var("ARES_HIP_ARCHS").ok();
    let rocm = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let archs: Vec<&str> = match named.as_deref() {
        Some("none") => Vec::new(),
        Some(list) => list.split(',').map(str::trim).collect(),
        None => HIP_DEFAULT.to_vec(),
    };
    for arch in &archs {
        if !arch.starts_with("gfx") {
            panic!("ARES_HIP_ARCHS: '{arch}' is no AMD target (gfx1201, gfx12-generic) nor 'none'");
        }
    }
    let asked = named.is_some() || env::var_os("HIPCXX").is_some();
    let compiler = env::var_os("HIPCXX").map(PathBuf::from).or_else(|| {
        let found = ["lib/llvm/bin/clang++", "llvm/bin/clang++"].map(|at| rocm.join(at));
        found.into_iter().find(|path| path.is_file())
    });
    let built = match compiler {
        _ if archs.is_empty() => &[][..],
        Some(compiler) => match compile_hip(&compiler, &rocm, &archs, out_dir) {
            Ok(()) => {
                if !asked {
                    println!(
                        "cargo:warning=the kernels are built for AMD's cards too ({}), with the \
                         ROCm in {}; ARES_HIP_ARCHS=none leaves them out and saves minutes",
                        archs.join(", "),
                        rocm.display()
                    );
                }
                &archs[..]
            }
            Err(error) if asked => {
                panic!("{error}\n(ARES_HIP_ARCHS=none builds without kernels for AMD's cards)")
            }
            Err(error) => {
                // The compiler's own first words: a warning is one line.
                let why = error.lines().find(|line| line.contains("error:")).unwrap_or(&error);
                println!(
                    "cargo:warning=the ROCm in {} does not build the kernels for AMD's cards ({}): \
                     ares-cuda is built without them, and those cards run through the Vulkan \
                     backend. ARES_HIP_ARCHS=none leaves them out without a try, and a target there \
                     (gfx1201) makes this an error with all the compiler said",
                    rocm.display(),
                    why.lines().next().unwrap_or_default().trim()
                );
                &[][..]
            }
        },
        None if named.is_some() => panic!(
            "ARES_HIP_ARCHS asks for AMD kernels and no HIP compiler was found under {}: set \
             ROCM_PATH to ROCm's directory or HIPCXX to its clang++",
            rocm.display()
        ),
        None => {
            println!(
                "cargo:warning=no ROCm in {}: ares-cuda is built without kernels for AMD's cards, \
                 which run through the Vulkan backend (ROCM_PATH or HIPCXX names it)",
                rocm.display()
            );
            &[][..]
        }
    };
    fs::write(out_dir.join("gfx.rs"), format!("&{built:?}\n")).expect("write gfx.rs");
    if built.is_empty() {
        for module in MODULES {
            fs::write(out_dir.join(format!("{module}.hipfb")), []).expect("write an empty bundle");
        }
    }
}

/// Compiles every module for `archs` with `compiler`, as many at once as cargo gives jobs: one of
/// the many-row expert modules takes minutes and more than a gigabyte. The first failure ends the
/// others and is the error.
fn compile_hip(compiler: &Path, rocm: &Path, archs: &[&str], out_dir: &Path) -> Result<(), String> {
    let jobs = env::var("NUM_JOBS").ok().and_then(|n| n.parse().ok()).unwrap_or(1usize).max(1);
    let libraries = ["lib/llvm/amdgcn/bitcode", "amdgcn/bitcode"]
        .map(|at| rocm.join(at))
        .into_iter()
        .find(|path| path.is_dir());
    let plain = asked("ARES_HIP_PLAIN");
    if plain {
        println!(
            "cargo:warning=ARES_HIP_PLAIN=1: AMD's kernels are built without the matrix \
             cores, a test build"
        );
    }
    let mut running = VecDeque::new();
    // The oldest compiler's end; a failure takes the others with it.
    let wait = |running: &mut VecDeque<(&str, Child)>| {
        let (module, child) = running.pop_front().expect("a running compiler");
        finish("clang", module, child).inspect_err(|_| {
            for (_, mut child) in running.drain(..) {
                let _ = child.kill();
                let _ = child.wait();
            }
        })
    };
    for module in MODULES {
        if NVIDIA_ONLY.contains(module) {
            fs::write(out_dir.join(format!("{module}.hipfb")), []).map_err(|e| e.to_string())?;
            continue;
        }
        if running.len() == jobs {
            wait(&mut running)?;
        }
        let mut cmd = Command::new(compiler);
        cmd.args(["-x", "hip", "--cuda-device-only", "--gpu-bundle-output", "-c"]);
        // A fifth of the size (43 MB for the three generic targets otherwise); HIP unpacks a
        // module when it loads it. Version 2 of the format is the one every ROCm 7 reads.
        cmd.arg("--offload-compress").env("COMPRESSED_BUNDLE_FORMAT_VERSION", "2");
        cmd.args(["-O3", "-std=c++20", "-fno-exceptions", "-mno-wavefrontsize64"]);
        // The device libraries of a ROCm and a clang of different ages differ in the list of
        // address spaces; and nvcc's `#pragma unroll` may ask for what clang's cannot do.
        cmd.args(["-Wno-linker-warnings", "-Wno-pass-failed"]);
        if plain {
            cmd.arg("-DARES_HIP_PLAIN=1");
        }
        cmd.arg(format!("--rocm-path={}", rocm.display()));
        if let Some(libraries) = &libraries {
            cmd.arg(format!("--rocm-device-lib-path={}", libraries.display()));
        }
        cmd.args(archs.iter().map(|arch| format!("--offload-arch={arch}")));
        // `kernels/hip` first: its cuda_fp16.h brings CUDA's names.
        cmd.args(["-I", "kernels/hip", "-I", "kernels", "-o"]);
        cmd.arg(out_dir.join(format!("{module}.hipfb"))).arg(source(module));
        running.push_back((*module, start(cmd)));
    }
    while !running.is_empty() {
        wait(&mut running)?;
    }
    Ok(())
}

/// Whether `ARES_CUDA_TURING_PATHS` asks for the Turing paths on every class: `1`, or unset
/// or `0` for each class's own.
fn turing_paths() -> bool {
    asked("ARES_CUDA_TURING_PATHS")
}

/// Whether the switch `var` is `1`; unset and `0` are no.
fn asked(var: &str) -> bool {
    match env::var(var).ok().as_deref() {
        None | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!("{var}: '{other}' is not 0 or 1"),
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
    for module in MODULES {
        fs::write(out_dir.join(format!("{module}.fatbin")), []).expect("write an empty module");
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
