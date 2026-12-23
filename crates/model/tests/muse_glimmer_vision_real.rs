//! Muse Glimmer's real projector against what llama.cpp computed for it. Needs files that are
//! not in the repository and says so when it skips:
//!
//! - `ARES_TEST_MUSE_MMPROJ`: `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, the file the dumps
//!   were made with;
//! - `ARES_TEST_MUSE_REF`: a directory of what llama.cpp's `llama-mtmd-debug` (50283ac0, CPU,
//!   `-p encode -n <side> --image <pattern> -fa off`, `MTMD_DEBUG_EMBEDDINGS=<file>`) wrote:
//!   `<pattern>-<side>-faoff.bin` (`[i32 rows][i32 width][f32 ...]`) and beside it `.sums`
//!   (its standard output: every node of the graph with its sum). The program makes the
//!   square image itself from the pattern's name, as [`pattern`] does here, and hands it to the
//!   tower as it is (values in 0..1, not normalised);
//! - `ARES_TEST_MUSE_SIDE`: the largest side to run, 476 unless set (the reference takes
//!   minutes on the CPU: 34 x 34 patches, of which three windows are cut at the edges).
//!
//! Run with `--nocapture` to see the distances and the times, with `ARES_TEST_MUSE_STAGES` set
//! also every stage's sum beside llama.cpp's.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use ares_gguf::Gguf;
use ares_model::muse_glimmer::vision::{Arithmetic, Config, Reference, Stage, Weights};
use common::helpers::env_path;

mod common;

/// A dump of `MTMD_DEBUG_EMBEDDINGS`: (rows, width, values).
fn read_dump(path: &Path) -> (usize, usize, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let int = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let values = bytes[8..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (int(0), int(4), values)
}

/// The sum llama.cpp printed for every named node of its graph (the first of a name).
fn read_sums(path: &Path) -> HashMap<String, f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let text = String::from_utf8_lossy(&bytes);
    let mut sums = HashMap::new();
    let mut name = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("common_debug_cb_eval:") {
            name = rest.split(" = (").next().map(|n| n.trim().to_owned());
        } else if let Some(value) = line.trim().strip_prefix("sum = ") {
            // The values of the tensor stand between its line and its sum.
            if let Some(node) = name.take() {
                sums.entry(node).or_insert_with(|| value.parse().unwrap());
            }
        }
    }
    sums
}

/// The root of the summed squared difference over that of `b`'s squares, and the largest
/// difference.
fn distance(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut d, mut n, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let diff = f64::from(*x) - f64::from(*y);
        d += diff * diff;
        n += f64::from(*y).powi(2);
        worst = worst.max(diff.abs());
    }
    ((d / n).sqrt(), worst)
}

/// The square image `llama-mtmd-debug` makes for a pattern (`tools/mtmd/debug/mtmd-debug.cpp`),
/// three `f32` a pixel in `0..=1`, in its arithmetic.
fn pattern(name: &str, side: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            let rgb = match name {
                "black" => [0.0; 3],
                "white" => [1.0; 3],
                "gray" => [0.5; 3],
                "cb" => [if (x + y) % 2 == 1 { 0.0 } else { 1.0 }; 3],
                "red" => [1.0, 0.0, 0.0],
                "green" => [0.0, 1.0, 0.0],
                "blue" => [0.0, 0.0, 1.0],
                "rainbow" => {
                    let (cx, cy) = (side as f32 / 2.0, side as f32 / 2.0);
                    let max_dist = (cx * cx + cy * cy).sqrt();
                    let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                    // The program's `3.14159265f` is this `f32`.
                    let mut hue = dy.atan2(dx) / (2.0 * std::f32::consts::PI);
                    if hue < 0.0 {
                        hue += 1.0;
                    }
                    let sat = ((dx * dx + dy * dy).sqrt() / max_dist).min(1.0);
                    let h6 = hue * 6.0;
                    let i6 = h6 as i32;
                    let f = h6 - i6 as f32;
                    let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
                    match i6 % 6 {
                        0 => [1.0, t, p],
                        1 => [q, 1.0, p],
                        2 => [p, 1.0, t],
                        3 => [p, q, 1.0],
                        4 => [t, p, 1.0],
                        _ => [1.0, p, q],
                    }
                }
                other => panic!("no pattern {other}"),
            };
            out[(y * side + x) * 3..(y * side + x + 1) * 3].copy_from_slice(&rgb);
        }
    }
    out
}

/// The cases of the directory up to the largest side: (pattern, side).
fn cases(dir: &Path) -> Vec<(String, usize)> {
    let largest = std::env::var("ARES_TEST_MUSE_SIDE").map_or(476, |s| s.parse().unwrap());
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let Some(stem) = name.strip_suffix("-faoff.bin") else { continue };
        let (pattern, side) = stem.rsplit_once('-').unwrap();
        let side: usize = side.parse().unwrap();
        if side <= largest {
            found.push((pattern.to_owned(), side));
        }
    }
    found.sort_by_key(|(pattern, side)| (*side, pattern.clone()));
    assert!(!found.is_empty(), "no dumps in {}", dir.display());
    found
}

/// How far a stage's sum may be from llama.cpp's, as a part of the sum of the magnitudes, up to
/// the end of the first block, for the reference with llama.cpp's roundings
/// (`Arithmetic::ForkCpu`): there the two have done the same operations on the same inputs and
/// differ by the order of `f32` sums and by a value that rounds the other way. Measured: 2.6e-5
/// at most.
const EARLY_SUM: f64 = 1e-4;
/// The same for every later stage, where the differences have grown (1.3e-3 at most, in the
/// last block).
const STAGE_SUM: f64 = 1e-2;
/// llama.cpp's CPU path quantizes the input of every Q4_1 and Q8_0 matrix to 8 bits, and 50
/// blocks carry that far: the reference with those roundings is 0.11 (`cb-224`) to 0.26
/// (`rainbow-224`) from the reference without. A value that differs in its last bit can round
/// the other way, by a step of 8 bits, and two computations that are not the same bit for bit
/// end up about that far apart, so the reference with them does not give llama.cpp's rows
/// either: it may be this many times that distance from them (measured 0.29 to 0.75 times). A
/// wrong tower is about 1 away; the stage sums hold every block closer.
const ROUNDING_NOISE: f64 = 1.5;
/// And this much besides, for images on which the roundings change little.
const FLOOR: f64 = 1e-3;

#[test]
fn the_real_projector_gives_llama_cpp_s_rows() {
    let (Some(path), Some(dir)) =
        (env_path("ARES_TEST_MUSE_MMPROJ"), env_path("ARES_TEST_MUSE_REF"))
    else {
        eprintln!("skipped: set ARES_TEST_MUSE_MMPROJ and ARES_TEST_MUSE_REF");
        return;
    };
    let gguf = Gguf::open(path).unwrap();
    let config = Config::from_gguf(&gguf).unwrap();
    assert_eq!(
        (config.patch, config.merge, config.n_embd, config.n_ff, config.n_layer, config.n_head),
        (14, 2, 1536, 8960, 50, 16)
    );
    assert_eq!((config.n_out, config.n_adapter, config.table_side), (6656, 4096, 32));
    let weights = Weights::load(&gguf, &config).unwrap();
    let mut rows_of = Vec::new();
    for (name, side) in cases(&dir) {
        let case = format!("{name}-{side}");
        let pixels = pattern(&name, side);
        let (rows, width, theirs) = read_dump(&dir.join(format!("{case}-faoff.bin")));
        let grid = side / config.align();
        assert_eq!((rows, width), (grid * grid, config.n_out), "{case}");
        assert!(theirs.iter().all(|v| v.is_finite()), "{case}: llama.cpp's rows");
        let sums = read_sums(&dir.join(format!("{case}-faoff.sums")));

        let (mut worst_early, mut worst) = (0.0f64, (0.0f64, String::new()));
        let mut compared = 0;
        let started = Instant::now();
        let fork = Reference::new(&config, &weights)
            .with_arithmetic(Arithmetic::ForkCpu)
            .encode_traced(&pixels, side, side, &mut |stage, values| {
                let Some(node) = stage.fork_name() else { return };
                assert!(values.iter().all(|v| v.is_finite()), "{case}: {node}");
                let theirs = *sums.get(&node).unwrap_or_else(|| panic!("{case}: no node {node}"));
                // Summed as llama.cpp sums it: one `f32` running sum in order.
                let sum = f64::from(values.iter().fold(0.0f32, |s, v| s + v));
                let size: f64 = values.iter().map(|v| f64::from(v.abs())).sum();
                let off = (sum - theirs).abs() / size.max(1e-30);
                if std::env::var_os("ARES_TEST_MUSE_STAGES").is_some() {
                    eprintln!("  {node}: sum {sum:.6e} llama.cpp {theirs:.6e} off {off:.1e}");
                }
                let early = match stage {
                    Stage::Positions | Stage::PreNorm => true,
                    Stage::Ln1(l) | Stage::QueryRotated(l) | Stage::KeyRotated(l) => l == 0,
                    Stage::Value(l) | Stage::AttentionOut(l) | Stage::Residual(l) => l == 0,
                    Stage::Ln2(l) | Stage::Block(l) => l == 0,
                    _ => false,
                };
                if early {
                    worst_early = worst_early.max(off);
                }
                if off > worst.0 {
                    worst = (off, node);
                }
                compared += 1;
            })
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(compared, 2 + 8 * config.n_layer + 2, "{case}: stages compared");
        assert_eq!((fork.nx * fork.ny, fork.width), (rows, config.n_out), "{case}");
        assert!(fork.data.iter().all(|v| v.is_finite()), "{case}: the rows");
        let (fork_rel, fork_max) = distance(&fork.data, &theirs);
        let exact = Reference::new(&config, &weights).encode(&pixels, side, side).unwrap();
        let (exact_rel, exact_max) = distance(&exact.data, &theirs);
        let (between, _) = distance(&fork.data, &exact.data);
        let largest = theirs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "{case}: {rows} rows, largest |value| {largest:.2}; with llama.cpp's roundings rel \
             {fork_rel:.2e} max {fork_max:.2e} (stage sums {worst_early:.1e} in the first block, \
             {:.1e} at {}), {seconds:.1} s; exact rel {exact_rel:.2e} max {exact_max:.2e}; the \
             two against each other rel {between:.2e}",
            worst.0, worst.1
        );
        assert!(worst_early < EARLY_SUM, "{case}: first block's sums off by {worst_early:.1e}");
        assert!(worst.0 < STAGE_SUM, "{case}: the sum of {} off by {:.1e}", worst.1, worst.0);
        let bound = ROUNDING_NOISE * between + FLOOR;
        assert!(fork_rel < bound, "{case}: rel {fork_rel:.2e}, bound {bound:.2e}");
        rows_of.push((case, theirs, bound));
    }
    // The bounds tell images apart: the rows of two images of a size are further apart than
    // twice the larger bound.
    for (i, (a, x, bound_a)) in rows_of.iter().enumerate() {
        for (b, y, bound_b) in &rows_of[i + 1..] {
            if x.len() == y.len() {
                let (rel, _) = distance(x, y);
                eprintln!("{a} against {b}: rel {rel:.2e}");
                assert!(rel > 2.0 * bound_a.max(*bound_b), "{a} and {b} are not told apart");
            }
        }
    }
}
