//! Compiles the GLSL compute shaders in `shaders/` to SPIR-V that the crate
//! embeds.
//!
//! The engine talks to Vulkan through the loader, which is loaded at run time,
//! so the shader compiler is needed to build and not to run. Every
//! `shaders/*.comp` becomes `$OUT_DIR/<name>.spv`; `shaders/*.glsl` are
//! includes and are not compiled on their own. The compilations run on all cores.
//!
//! The weight kernels (`mmvq_*.comp`, `mmvf_*.comp`) are built in a shape per kernel (see
//! `Shape`): output rows per warp, one shader for each number of activation rows (1 to 8,
//! `-DARES_NB`) instead of one that cuts a loop of 8 by a branch, and blocks per trip of the
//! loop (`-DARES_UNROLL`). `$OUT_DIR/shader_images.rs` lists every shader with its variants
//! for the host.
//!
//! The kernels over the device layouts (`mml_repack.glsl`, `mml_near.glsl`, `mml_wide.glsl`)
//! are templates: one source compiled once per weight type that has a device layout
//! (`-DLT_TYPE`) and, for the products, per shape (`LAYOUT_SHAPES`), into
//! `mml_<shape>_<type>.spv`.
//!
//! The f16 prefill kernels without cooperative matrices (`mm_tf_<type>` and `mm_th_<type>`, f32
//! and f16 accumulation) are generated per weight type from `mm_tile_head.glsl`, the type's
//! decoder and `mm_tile_core.glsl`.
//!
//! Environment:
//! - `GLSLC`: path of the compiler (default: `glslc` on `PATH`, then
//!   `$VULKAN_SDK/bin/glslc`, `/usr/bin/glslc`, `/usr/local/bin/glslc`).
//! - `ARES_SWEEP=rows,per_batch,unroll` (for example `4,1,2`): builds every weight kernel in
//!   that shape, for measuring the choices with `vk_mmvq_bench`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Output rows of the matrix kernel that one workgroup computes. The shader
/// takes it as `ARES_MATVEC_ROWS`; the host divides the launch by it. Defined
/// here so that the two cannot disagree.
const MATVEC_ROWS: u32 = 4;

/// The launch shape of the quantized weight kernels (`ARES_MMVQ_WARPS` and
/// `ARES_MMVQ_ROWS` in `shaders/mmvq.glsl`): a workgroup of this many warps of 32
/// lanes, each warp computing `rows` output rows. The same numbers as the CUDA kernels'
/// `ARES_MMVQ_WARPS` / `ARES_MMVQ_ROWS`; defined here so that the shaders and the
/// launch cannot disagree.
const MMVQ_WARPS: u32 = 4;

/// How one weight kernel is built. Measured per type on the two development cards
/// (`vk_mmvq_bench`), see `docs/dev/architecture/vulkan.md`.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// Output rows per warp.
    rows: u32,
    /// One shader per number of activation rows (1 to 8), each with its loop over the
    /// rows unrolled to exactly that many, instead of one shader that cuts a loop of 8
    /// by a branch.
    per_batch: bool,
    /// Blocks of a row that a lane loads before it uses any (1, 2 or 4).
    unroll: u32,
}

/// What fits most types on both development cards: 4 rows per warp, a shader per number of
/// activation rows, no unrolling over blocks.
const DEFAULT_SHAPE: Shape = Shape { rows: 4, per_batch: true, unroll: 1 };

/// The kernels for which another shape was faster, as (name, rows, per_batch, unroll). Chosen
/// by `vk_mmvq_bench` over rows in {2, 4, 8} x unroll in {1, 2} with a shader per batch (and
/// the original 2 rows with the loop cut by a branch), on an RTX 4070 and an RTX 3060: the
/// shape with the least mean ratio to the best of the shapes over 1, 2, 4 and 8 rows and both
/// cards; for these the default was 1.5 to 7 % worse on that measure.
const SHAPES: [(&str, u32, bool, u32); 14] = [
    ("mmvq_q5_K", 8, true, 1),
    ("mmvq_q6_K", 4, true, 2),
    ("mmvq_q3_K", 4, true, 2),
    ("mmvq_q8_0", 2, true, 2),
    ("mmvq_q4_0", 8, true, 1),
    ("mmvq_q4_1", 4, true, 2),
    ("mmvq_q5_0", 8, true, 1),
    ("mmvq_q5_1", 4, true, 2),
    ("mmvq_q2_K", 8, true, 1),
    ("mmvq_tq2_0", 8, true, 2),
    ("mmvq_mxfp4", 4, true, 2),
    ("mmvf_f32", 2, false, 1),
    ("mmvf_f16", 4, true, 2),
    ("mmvf_bf16", 4, true, 2),
];

/// The families of shaders that are built a second time in narrow warps (`shaders/warp.glsl`,
/// `-DARES_NARROW=1`) as `<name>_narrow`: for devices whose lanes have too few registers in
/// subgroups of 32 (Intel's). `module::warped` picks.
const NARROW: [&str; 9] = [
    "mmvq_",
    "mmvf_",
    "mmvx_",
    "expert_gate_up_",
    "expert_down_",
    "attn_item_",
    "layer_head_norm",
    "layer_attn_prep",
    "layer_conv_window",
];

/// Output rows a narrow warp of a weight kernel computes.
const NARROW_ROWS: u32 = 4;

/// The decode kernels in narrow warps for many rows, `mmvq_<type>_run<n>x<rows>`: the activation
/// rows of a launch, for all of which a weight is decoded once, and the output rows of a warp. A
/// lane keeps a sum of each pair of them; which shape is faster depends on the weight type, so the
/// load measures (`src/kernels/paths.rs`).
const RUNS: [(u32, u32); 2] = [(16, 2), (16, 4)];

/// The output rows a narrow warp of the weight kernel `name` computes; `ARES_NARROW_ROWS=n` gives
/// every weight kernel `n`, for measuring.
fn narrow_rows(_name: &str) -> u32 {
    env::var("ARES_NARROW_ROWS")
        .map_or(NARROW_ROWS, |n| n.trim().parse().expect("ARES_NARROW_ROWS"))
}

/// The weight types with a device layout, in the order of `LT_TYPE` in
/// `shaders/mml_types.glsl` (`ares_quant::layout::spec` lists the same twelve).
const LAYOUT_TYPES: [&str; 12] = [
    "q4_K", "q5_K", "q6_K", "q3_K", "q2_K", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_xs",
    "iq4_nl",
];

/// The kernels over a device layout: the name of the shape, the template and its
/// definitions. The shapes are those of CUDA's `kernels/mmr.cuh`: up to 8, 16, 32 and 64
/// activation rows per workgroup, with f32 accumulation (`f`) or, for the wide ones, f16
/// accumulation added to f32 every 64 values (`h`).
const LAYOUT_SHAPES: [(&str, &str, &[&str]); 7] = [
    ("repack", "mml_repack.glsl", &[]),
    ("r8f", "mml_near.glsl", &["-DARES_NB=1"]),
    ("r16f", "mml_near.glsl", &["-DARES_NB=2"]),
    ("r32f", "mml_wide.glsl", &["-DARES_NBT=2", "-DARES_ACC32=1"]),
    ("r32h", "mml_wide.glsl", &["-DARES_NBT=2", "-DARES_ACC32=0"]),
    ("r64f", "mml_wide.glsl", &["-DARES_NBT=4", "-DARES_ACC32=1"]),
    ("r64h", "mml_wide.glsl", &["-DARES_NBT=4", "-DARES_ACC32=0"]),
];

/// The weight types of the f16 prefill kernels without cooperative matrices (`mm_t{f,h}_<type>`,
/// generated from `shaders/mm_tile_head.glsl`): every type with a decoder `shaders/mmd_<type>.glsl`,
/// the types of the kernels on cooperative matrices (`GENERIC` in `src/prefill.rs`).
const TILE_TYPES: [&str; 28] = [
    "q4_K", "q5_K", "q6_K", "q3_K", "q2_K", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "f32", "f16",
    "bf16", "iq4_nl", "iq4_xs", "mxfp4", "nvfp4", "q2_0", "q1_0", "tq2_0", "tq1_0", "iq2_xxs",
    "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
];

/// The many-row expert kernels (`shaders/expert_rows_head.glsl`): per weight type of
/// [`TILE_TYPES`], the roles with their `ER_DOWN`, and the families with their letter in the
/// kernels' names, their `ER_COOP` and the pairs a workgroup takes (`ER_NT`). `src/expert_rows.rs`
/// names them the same way.
const ROWS_ROLES: [(&str, u32); 2] = [("gate_up", 0), ("down", 1)];
const ROWS_FAMILIES: [(&str, u32, &[u32]); 2] = [("m", 1, &[16, 32, 64]), ("t", 0, &[32, 64])];

/// The attention kernel over items (`shaders/attn_item.glsl`): a template compiled per head
/// size and per capacity in vectors (the formats of K and V are specialization constants of
/// the pipeline). `src/attention.rs` names them the same way.
const ATTENTION_ITEMS: [(&str, &[&str]); 4] = [
    ("attn_item_d128_v8", &["-DATTN_D=128", "-DATTN_NV=8"]),
    ("attn_item_d128_v16", &["-DATTN_D=128", "-DATTN_NV=16"]),
    ("attn_item_d256_v8", &["-DATTN_D=256", "-DATTN_NV=8"]),
    ("attn_item_d256_v16", &["-DATTN_D=256", "-DATTN_NV=16"]),
];

/// The sampler's kernels that compute in double precision (`shaders/sample_double.glsl`): each is
/// built a second time as `<name>_soft`, with that arithmetic in 64-bit integers, for devices
/// without `shaderFloat64`. `src/sampler.rs` picks by the device.
const SOFT_DOUBLE: [&str; 4] =
    ["sample_stage_decide", "sample_miro1_decide", "lp_finish", "sample_probe"];

/// The attention of the image tower (`shaders/tower_attention_tile.glsl`): a template compiled
/// per head size (`TOWER_D`), the name, the template and its definitions. `src/tower.rs` names
/// them the same way. The head size is a build variant of the kernel: 72 is the Qwen3.8
/// projectors', 96 Muse Glimmer's, 128 pixtral's.
const TOWER_ATTENTION: [(&str, &str, &[&str]); 6] = [
    ("tower_attention_tile_d72", "tower_attention_tile.glsl", &["-DTOWER_D=72"]),
    ("tower_attention_cm_d72", "tower_attention_cm.glsl", &["-DTOWER_D=72"]),
    ("tower_attention_tile_d96", "tower_attention_tile.glsl", &["-DTOWER_D=96"]),
    ("tower_attention_cm_d96", "tower_attention_cm.glsl", &["-DTOWER_D=96"]),
    ("tower_attention_tile_d128", "tower_attention_tile.glsl", &["-DTOWER_D=128"]),
    ("tower_attention_cm_d128", "tower_attention_cm.glsl", &["-DTOWER_D=128"]),
];

/// The pairs a workgroup of the many-row expert kernels in narrow warps takes (`ER_RUN`;
/// `RUN_PAIRS` in `src/expert_rows.rs`).
const EXPERT_RUN: u32 = 16;

/// The weight types of the experts' decode kernels (`shaders/expert_ffn.glsl`, a template over
/// the type): the name in the kernels' names and the file that defines the type. Every weight
/// type a GGUF file can carry, as on CUDA (`kernels/experts.cu`).
const EXPERT_TYPES: [(&str, &str); 28] = [
    ("q4_K", "mmvq_q4_K.glsl"),
    ("q5_K", "mmvq_q5_K.glsl"),
    ("q6_K", "mmvq_q6_K.glsl"),
    ("q3_K", "mmvq_q3_K.glsl"),
    ("q2_K", "mmvq_q2_K.glsl"),
    ("iq4_xs", "mmvq_iq4_xs.glsl"),
    ("iq4_nl", "mmvq_iq4_nl.glsl"),
    ("iq3_s", "mmvq_iq3_s.glsl"),
    ("iq3_xxs", "mmvq_iq3_xxs.glsl"),
    ("iq2_s", "mmvq_iq2_s.glsl"),
    ("iq2_xs", "mmvq_iq2_xs.glsl"),
    ("iq2_xxs", "mmvq_iq2_xxs.glsl"),
    ("iq1_s", "mmvq_iq1_s.glsl"),
    ("iq1_m", "mmvq_iq1_m.glsl"),
    ("q8_0", "mmvq_q8_0.glsl"),
    ("q4_0", "mmvq_q4_0.glsl"),
    ("q4_1", "mmvq_q4_1.glsl"),
    ("q5_0", "mmvq_q5_0.glsl"),
    ("q5_1", "mmvq_q5_1.glsl"),
    ("tq1_0", "mmvq_tq1_0.glsl"),
    ("tq2_0", "mmvq_tq2_0.glsl"),
    ("mxfp4", "mmvq_mxfp4.glsl"),
    ("nvfp4", "mmvq_nvfp4.glsl"),
    ("q1_0", "mmvq_q1_0.glsl"),
    ("q2_0", "mmvq_q2_0.glsl"),
    ("f32", "expert_f32.glsl"),
    ("f16", "expert_f16.glsl"),
    ("bf16", "expert_bf16.glsl"),
];

/// The experts' kernels for steps of up to this many rows (CUDA's `_r1`, `_r2`, `_r4` and the
/// kernels of 8): each issues the work of all its rows for every expert.
const EXPERT_ROWS: [u32; 4] = [1, 2, 4, 8];

/// The roles of the experts' kernels: the name, the define that selects it in the template, the
/// warps of a workgroup and the output rows of a warp (CUDA's `ARES_EXPERT_GU_WARPS`, and
/// `ARES_MMVQ_WARPS` and `ARES_MMVQ_ROWS` for down).
const EXPERT_ROLES: [(&str, &str, u32, u32); 2] =
    [("gate_up", "EXPERT_GATE_UP", 8, 1), ("down", "EXPERT_DOWN", 4, 2)];

/// The quantized types of the weight kernel that multiplies unquantized activations
/// (`shaders/mmvx.glsl`, `Kernels::matvec_exact`): the name and the ggml type id. Every quantized
/// weight type, as on CUDA (`kernels/mmv_exact.cuh`); the floats take their own kernels.
const EXACT_TYPES: [(&str, u32); 25] = [
    ("q4_0", 2),
    ("q4_1", 3),
    ("q5_0", 6),
    ("q5_1", 7),
    ("q8_0", 8),
    ("q2_K", 10),
    ("q3_K", 11),
    ("q4_K", 12),
    ("q5_K", 13),
    ("q6_K", 14),
    ("iq2_xxs", 16),
    ("iq2_xs", 17),
    ("iq3_xxs", 18),
    ("iq1_s", 19),
    ("iq4_nl", 20),
    ("iq3_s", 21),
    ("iq2_s", 22),
    ("iq4_xs", 23),
    ("iq1_m", 29),
    ("tq1_0", 34),
    ("tq2_0", 35),
    ("mxfp4", 39),
    ("nvfp4", 40),
    ("q1_0", 41),
    ("q2_0", 42),
];

/// The shape of the kernel `name` (`mmvq_q4_K`, ...). `ARES_SWEEP=rows,per_batch,unroll`
/// (for example `4,1,0`) gives it to every kernel, for measuring the choices.
fn shape_of(name: &str) -> Shape {
    if let Ok(sweep) = env::var("ARES_SWEEP") {
        let v: Vec<u32> = sweep.split(',').map(|x| x.trim().parse().expect("ARES_SWEEP")).collect();
        return Shape { rows: v[0], per_batch: v[1] != 0, unroll: v[2] };
    }
    SHAPES
        .iter()
        .find(|(n, ..)| *n == name)
        .map_or(DEFAULT_SHAPE, |&(_, rows, per_batch, unroll)| Shape { rows, per_batch, unroll })
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=ARES_SWEEP");
    println!("cargo:rerun-if-env-changed=ARES_NARROW_ROWS");
    println!("cargo:rerun-if-env-changed=ARES_LT_STREAM");
    println!("cargo:rerun-if-env-changed=ARES_LT_KS");
    println!("cargo:rerun-if-env-changed=ARES_LT_DEPTH");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let glslc = find_glslc().unwrap_or_else(|| {
        panic!(
            "glslc was not found. The shader compiler from the Vulkan SDK (or the shaderc \
             package) is needed to build the kernels; set GLSLC to the compiler."
        )
    });

    fs::write(
        out.join("shader_constants.rs"),
        format!(
            "/// Output rows per workgroup of `matvec_q4_K`.\n\
             #[allow(dead_code)]\n\
             pub(crate) const MATVEC_ROWS: u32 = {MATVEC_ROWS};\n\
             /// Threads per workgroup of the quantized weight kernels.\n\
             #[allow(dead_code)]\n\
             pub(crate) const MMVQ_THREADS: u32 = {};\n\
             /// Warps per workgroup of the quantized weight kernels.\n\
             #[allow(dead_code)]\n\
             pub(crate) const MMVQ_WARPS: u32 = {MMVQ_WARPS};\n",
            MMVQ_WARPS * 32,
        ),
    )
    .expect("write shader_constants.rs");

    let mut sources: Vec<PathBuf> = fs::read_dir("shaders")
        .expect("the shaders directory")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "comp"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "shaders/ holds no .comp file");

    // The weight kernels come in variants (see `Shape`); everything else is one shader.
    let mut images = String::from(
        "pub(crate) struct Image {\n    pub name: &'static str,\n    pub rows: u32,\n    \
         pub variants: &'static [&'static [u8]],\n    \
         /// The variants in narrow warps (`shaders/warp.glsl`), and the output rows of such a \
         warp.\n    \
         pub narrow: &'static [&'static [u8]],\n    pub narrow_rows: u32,\n    \
         /// The kernels in narrow warps for many rows: the activation rows of a launch, the output \
         rows of a warp, and the SPIR-V.\n    \
         pub runs: &'static [(u32, u32, &'static [u8])],\n}\n\n\
         pub(crate) static IMAGES: &[Image] = &[\n",
    );
    // The compilations are independent: collect them, run them on all cores.
    #[derive(Clone)]
    struct Job {
        source: PathBuf,
        target: PathBuf,
        rows: u32,
        batch: u32,
        unroll: u32,
        /// Definitions of a template's variant; they replace the weight kernels' own.
        defines: Vec<String>,
        /// Whether it is the form in narrow warps.
        narrow: bool,
    }
    let mut jobs = Vec::new();
    let mut listing = Vec::new();
    for source in sources {
        let name = source.file_stem().expect("a file name").to_string_lossy().into_owned();
        let weight = name.starts_with("mmvq_") || name.starts_with("mmvf_");
        let shape = if weight { shape_of(&name) } else { DEFAULT_SHAPE };
        // Only the weight kernels are built for a number of rows. Any other shader is compiled
        // once: more jobs would write the same file at the same time.
        let batches: Vec<u32> = if weight && shape.per_batch { (1..=8).collect() } else { vec![0] };
        let mut variants = Vec::new();
        for n in batches {
            let file = if weight { format!("{name}_b{n}") } else { name.clone() };
            jobs.push(Job {
                source: source.clone(),
                target: out.join(format!("{file}.spv")),
                rows: shape.rows,
                batch: n,
                unroll: shape.unroll,
                defines: Vec::new(),
                narrow: false,
            });
            variants.push(file);
        }
        for (n, rows) in RUNS.into_iter().filter(|_| name.starts_with("mmvq_")) {
            jobs.push(Job {
                source: source.clone(),
                target: out.join(format!("{name}_run{n}x{rows}.spv")),
                rows,
                batch: n,
                unroll: 1,
                defines: Vec::new(),
                narrow: true,
            });
        }
        listing.push((name, shape.rows, variants));
    }
    for (id, ty) in LAYOUT_TYPES.iter().enumerate() {
        for (shape, template, defines) in LAYOUT_SHAPES {
            let name = format!("mml_{shape}_{ty}");
            let mut defines: Vec<String> = defines.iter().map(|d| (*d).to_owned()).collect();
            defines.push(format!("-DLT_TYPE={id}"));
            // ARES_LT_STREAM=0 or 1 overrides how a template loads the planes, for measuring.
            if let Ok(stream) = env::var("ARES_LT_STREAM") {
                defines.push(format!("-DLT_STREAM={stream}"));
            }
            // ARES_LT_DEPTH=n: how many steps ahead the codes are asked for, for measuring.
            if let Ok(depth) = env::var("ARES_LT_DEPTH") {
                defines.push(format!("-DLT_DEPTH={depth}"));
            }
            // ARES_LT_KS=n: the stripes of K of the kernels of few rows, for measuring.
            if let Ok(stripes) = env::var("ARES_LT_KS") {
                defines.push(format!("-DARES_KS={stripes}"));
            }
            jobs.push(Job {
                source: Path::new("shaders").join(template),
                target: out.join(format!("{name}.spv")),
                rows: 0,
                batch: 0,
                unroll: 0,
                defines,
                narrow: false,
            });
            listing.push((name.clone(), 0, vec![name]));
        }
    }
    // The sampler's kernels with doubles, once more in 64-bit integers.
    for name in SOFT_DOUBLE {
        let variant = format!("{name}_soft");
        jobs.push(Job {
            source: Path::new("shaders").join(format!("{name}.comp")),
            target: out.join(format!("{variant}.spv")),
            rows: 0,
            batch: 0,
            unroll: 0,
            defines: vec!["-DARES_SOFT_DOUBLE=1".to_owned()],
            narrow: false,
        });
        listing.push((variant.clone(), 0, vec![variant]));
    }
    for (name, defines) in ATTENTION_ITEMS {
        jobs.push(Job {
            source: Path::new("shaders").join("attn_item.glsl"),
            target: out.join(format!("{name}.spv")),
            rows: 0,
            batch: 0,
            unroll: 0,
            defines: defines.iter().map(|d| (*d).to_owned()).collect(),
            narrow: false,
        });
        listing.push((name.to_owned(), 0, vec![name.to_owned()]));
    }
    for (name, template, defines) in TOWER_ATTENTION {
        jobs.push(Job {
            source: Path::new("shaders").join(template),
            target: out.join(format!("{name}.spv")),
            rows: 0,
            batch: 0,
            unroll: 0,
            defines: defines.iter().map(|d| (*d).to_owned()).collect(),
            narrow: false,
        });
        listing.push((name.to_owned(), 0, vec![name.to_owned()]));
    }
    // The experts' kernels: a source of three includes per type and role, written here, compiled
    // for each number of rows.
    let generated = out.join("expert_src");
    fs::create_dir_all(&generated).expect("create the directory of generated shaders");
    for (ty, file) in EXPERT_TYPES {
        for (role, define, warps, rows) in EXPERT_ROLES {
            let name = format!("expert_{role}_{ty}");
            let source = generated.join(format!("{name}.comp"));
            fs::write(
                &source,
                format!(
                    "#version 450\n#define {define} 1\n#include \"mmvq_common.glsl\"\n\
                     #include \"{file}\"\n#include \"expert_ffn.glsl\"\n"
                ),
            )
            .expect("write a generated shader");
            let mut variants = Vec::new();
            for n in EXPERT_ROWS {
                let variant = format!("{name}_r{n}");
                jobs.push(Job {
                    source: source.clone(),
                    target: out.join(format!("{variant}.spv")),
                    rows: 0,
                    batch: 0,
                    unroll: 0,
                    defines: vec![
                        format!("-DARES_MMVQ_WARPS={warps}"),
                        format!("-DARES_MMVQ_ROWS={rows}"),
                        format!("-DARES_NB={n}"),
                    ],
                    narrow: false,
                });
                variants.push(variant);
            }
            listing.push((name, rows, variants));
        }
    }
    // The many-row expert kernels in narrow warps, for the quantized types
    // (`shaders/expert_runs.glsl`).
    for (ty, file) in EXPERT_TYPES {
        if ["f32", "f16", "bf16"].contains(&ty) {
            continue;
        }
        let source = generated.join(format!("expert_runs_{ty}.comp"));
        fs::write(
            &source,
            format!(
                "#version 450\n#include \"mmvq_common.glsl\"\n#include \"{file}\"\n\
                 #include \"expert_runs.glsl\"\n"
            ),
        )
        .expect("write a generated shader");
        for (role, down) in [("gate_up", 0), ("down", 1)] {
            let name = format!("expert_runs_{role}_{ty}");
            jobs.push(Job {
                source: source.clone(),
                target: out.join(format!("{name}.spv")),
                rows: 0,
                batch: 0,
                unroll: 0,
                defines: vec![
                    "-DARES_MMVQ_WARPS=4".to_owned(),
                    format!("-DER_RUN={EXPERT_RUN}"),
                    format!("-DER_DOWN={down}"),
                ],
                narrow: true,
            });
            listing.push((name.clone(), 0, vec![name]));
        }
    }
    // The f16 prefill kernels without cooperative matrices: a source of four includes per type
    // (`shaders/mm_tile_head.glsl`), the same decoders as the kernels on cooperative matrices.
    for ty in TILE_TYPES {
        let source = generated.join(format!("mm_t_{ty}.comp"));
        fs::write(
            &source,
            format!(
                "#version 450\n#include \"mm_tile_head.glsl\"\n#include \"mmd_{ty}.glsl\"\n\
                 #include \"mmw_unit.glsl\"\n#include \"mm_tile_core.glsl\"\n"
            ),
        )
        .expect("write a generated shader");
        // f32 accumulation, and f16 accumulation flushed to f32 every 64 values of K.
        for (accumulation, acc32) in [("f", 1), ("h", 0)] {
            let name = format!("mm_t{accumulation}_{ty}");
            jobs.push(Job {
                source: source.clone(),
                target: out.join(format!("{name}.spv")),
                rows: 0,
                batch: 0,
                unroll: 0,
                defines: vec![format!("-DARES_ACC32={acc32}")],
                narrow: false,
            });
            listing.push((name.clone(), 0, vec![name]));
        }
    }
    // The many-row expert kernels: a source per type of the same decoders, compiled per role,
    // family and number of pairs.
    for ty in TILE_TYPES {
        let source = generated.join(format!("expert_rows_{ty}.comp"));
        fs::write(
            &source,
            format!(
                "#version 450\n#include \"expert_rows_head.glsl\"\n#include \"mmd_{ty}.glsl\"\n\
                 #include \"expert_rows_core.glsl\"\n"
            ),
        )
        .expect("write a generated shader");
        for (role, down) in ROWS_ROLES {
            for (family, coop, pairs) in ROWS_FAMILIES {
                for n in pairs {
                    let name = format!("expert_rows_{role}_{family}{n}_{ty}");
                    jobs.push(Job {
                        source: source.clone(),
                        target: out.join(format!("{name}.spv")),
                        rows: 0,
                        batch: 0,
                        unroll: 0,
                        defines: vec![
                            format!("-DER_DOWN={down}"),
                            format!("-DER_COOP={coop}"),
                            format!("-DER_NT={n}"),
                        ],
                        narrow: false,
                    });
                    listing.push((name.clone(), 0, vec![name]));
                }
            }
        }
    }
    // The exact weight kernels: a source per type, compiled for each number of rows as the
    // float kernels are.
    for (ty, id) in EXACT_TYPES {
        let name = format!("mmvx_{ty}");
        let source = generated.join(format!("{name}.comp"));
        fs::write(
            &source,
            format!(
                "#version 450\n#include \"mmvq_common.glsl\"\n#define EXACT_TY {id}\n\
                 #include \"mmvx.glsl\"\n"
            ),
        )
        .expect("write a generated shader");
        let mut variants = Vec::new();
        for n in 1..=8 {
            let variant = format!("{name}_b{n}");
            jobs.push(Job {
                source: source.clone(),
                target: out.join(format!("{variant}.spv")),
                rows: 0,
                batch: 0,
                unroll: 0,
                defines: vec![
                    format!("-DARES_MMVQ_WARPS={MMVQ_WARPS}"),
                    format!("-DARES_MMVQ_ROWS={}", DEFAULT_SHAPE.rows),
                    format!("-DARES_NB={n}"),
                ],
                narrow: false,
            });
            variants.push(variant);
        }
        listing.push((name, DEFAULT_SHAPE.rows, variants));
    }
    // The forms in narrow warps, beside the wide ones.
    let is_narrow = |name: &str| NARROW.iter().any(|family| name.starts_with(family));
    let narrow: Vec<Job> = jobs
        .iter()
        .filter(|job| !job.narrow)
        .filter_map(|job| {
            let name = job.target.file_stem().expect("a file name").to_string_lossy();
            is_narrow(&name).then(|| {
                let mut twin = job.clone();
                twin.target = out.join(format!("{name}_narrow.spv"));
                twin.narrow = true;
                if name.starts_with("mm") {
                    twin.rows = narrow_rows(&name);
                    for define in &mut twin.defines {
                        if define.starts_with("-DARES_MMVQ_ROWS=") {
                            *define = format!("-DARES_MMVQ_ROWS={}", twin.rows);
                        }
                    }
                }
                twin
            })
        })
        .collect();
    jobs.extend(narrow);
    let next = AtomicUsize::new(0);
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let threads = thread::available_parallelism().map_or(1, |n| n.get()).min(jobs.len());
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    if failure.lock().expect("lock").is_some() {
                        break;
                    }
                    let mut cmd = Command::new(&glslc);
                    // Vulkan 1.2 is the baseline of the crate: buffer device addresses,
                    // timeline semaphores and subgroup operations are all core there.
                    // -Werror makes a shader warning fail the build instead of scrolling by.
                    cmd.args(["--target-env=vulkan1.2", "-fshader-stage=compute", "-O", "-Werror"]);
                    cmd.arg("-I").arg("shaders");
                    if job.defines.is_empty() {
                        cmd.arg(format!("-DARES_MATVEC_ROWS={MATVEC_ROWS}"));
                        cmd.arg(format!("-DARES_MMVQ_WARPS={MMVQ_WARPS}"));
                        cmd.arg(format!("-DARES_MMVQ_ROWS={}", job.rows));
                        cmd.arg(format!("-DARES_NB={}", job.batch));
                        cmd.arg(format!("-DARES_UNROLL={}", job.unroll));
                    } else {
                        cmd.args(&job.defines);
                    }
                    if job.narrow {
                        cmd.arg("-DARES_NARROW=1");
                    }
                    cmd.arg("-o").arg(&job.target).arg(&job.source);
                    let output = cmd
                        .output()
                        .unwrap_or_else(|e| panic!("cannot run {}: {e}", glslc.display()));
                    if !output.status.success() {
                        *failure.lock().expect("lock") = Some(format!(
                            "glslc failed on {} ({}):\n{}{}",
                            job.source.display(),
                            output.status,
                            String::from_utf8_lossy(&output.stdout),
                            String::from_utf8_lossy(&output.stderr)
                        ));
                    }
                }
            });
        }
    });
    if let Some(message) = failure.into_inner().expect("lock") {
        panic!("{message}");
    }
    for (name, rows, variants) in listing {
        let listed = |suffix: &str| {
            variants
                .iter()
                .map(|v| {
                    format!(
                        "include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{v}{suffix}.spv\")) as &[u8]"
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let narrow = if is_narrow(&name) { listed("_narrow") } else { String::new() };
        let narrow_rows = if name.starts_with("mm") { narrow_rows(&name) } else { rows };
        let runs: Vec<String> = RUNS
            .into_iter()
            .filter(|_| name.starts_with("mmvq_"))
            .map(|(n, rows)| {
                format!(
                    "({n}, {rows}, include_bytes!(concat!(env!(\"OUT_DIR\"), \
                     \"/{name}_run{n}x{rows}.spv\")) as &[u8])"
                )
            })
            .collect();
        images.push_str(&format!(
            "    Image {{ name: \"{name}\", rows: {rows}, variants: &[{}], narrow: &[{narrow}], \
             narrow_rows: {narrow_rows}, runs: &[{}] }},\n",
            listed(""),
            runs.join(", ")
        ));
    }
    images.push_str("];\n");
    fs::write(out.join("shader_images.rs"), images).expect("write shader_images.rs");
}

fn find_glslc() -> Option<PathBuf> {
    if let Some(path) = env::var_os("GLSLC") {
        return Some(PathBuf::from(path));
    }
    let mut candidates = Vec::new();
    if let Some(paths) = env::var_os("PATH") {
        candidates.extend(env::split_paths(&paths).map(|dir| dir.join("glslc")));
    }
    if let Some(root) = env::var_os("VULKAN_SDK") {
        candidates.push(Path::new(&root).join("bin/glslc"));
    }
    candidates.push(PathBuf::from("/usr/bin/glslc"));
    candidates.push(PathBuf::from("/usr/local/bin/glslc"));
    candidates.into_iter().find(|path| path.is_file())
}
