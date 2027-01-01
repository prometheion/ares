//! What the weight kernels of a device were measured to be when the model was
//! loaded, for the log: whether its tensor cores add f16 products into f32 at
//! full rate, which path of the tile kernels each weight type of the file's
//! layout takes, and which kernels of the device layout serve the rows above a
//! decode step's; and which decode kernels the routed experts take. Every card
//! is measured, capped or not, and the faster path runs; there is no option for
//! another (issue #54).

use ares_core::units::Bytes;
use ares_cuda::{
    ExpertChoice, ExpertShape, Fp4Times, MixerReadShape, PrefillChoice, PrefillPath, READ_ROWS,
    ReadChoice, RowsChoice,
};
use ares_gpu::{
    GangChoice, LayoutSummary, MatrixCheck, MatrixOutcome, PrefillFamily, PrefillKernels,
};
use ares_model::dense::LayoutReport;
use ares_model::dflash::LayoutLoad;

use super::join;

/// The log's line of one device, without its number. `nvidia` says whether the device is an
/// NVIDIA GPU (every CUDA device, and a Vulkan device of that vendor): only there the line names
/// the tensor cores and the cap of GeForce cards; other vendors' matrix units are named as such.
/// `family` is which kernels serve a Vulkan device's f16 tile path (`None` on CUDA): a device
/// without matrix units runs them on shared memory, and one with both took the faster by a
/// probe at load.
pub(crate) fn products_line(
    full_rate: bool,
    nvidia: bool,
    family: Option<PrefillFamily>,
    paths: &[PrefillChoice],
    tables: &[LayoutSummary],
) -> String {
    let units = if nvidia { "the tensor cores" } else { "the matrix units" };
    let rate = if let Some(tiles @ PrefillFamily { kernels: PrefillKernels::Tiles, .. }) = &family {
        let units = if tiles.matrix_units { "" } else { "no matrix units: " };
        match tiles.accumulation_ms {
            Some([f32_sums, f16_sums]) if full_rate => format!(
                "{units}the tile kernels in shared memory sum f16 products in f32, about as fast \
                 as in f16 (a probe product: {f32_sums:.3} ms with f32 sums, {f16_sums:.3} ms \
                 with f16)"
            ),
            Some([f32_sums, f16_sums]) => format!(
                "{units}the tile kernels in shared memory sum f16 products in f16 (flushed to f32 \
                 every 64 values), faster than in f32 (a probe product: {f32_sums:.3} ms with f32 \
                 sums, {f16_sums:.3} ms with f16)"
            ),
            None => format!("{units}the tile kernels in shared memory sum f16 products in f32"),
        }
    } else if full_rate {
        format!("{units} add f16 products into f32 at full rate")
    } else if nvidia {
        format!(
            "{units} add f16 products into f32 at half the rate of f16 sums (the cap of GeForce \
             cards, which gpu-unlock lifts)"
        )
    } else {
        format!("{units} add f16 products into f32 at half the rate of f16 sums")
    };
    let mut parts = vec![rate];
    // Where the tiles serve the file's layout, the device layout still runs on the matrix units,
    // at their own rate.
    if let Some(PrefillFamily {
        kernels: PrefillKernels::Tiles,
        matrix_full_rate: Some(matrix_full_rate),
        ..
    }) = family
    {
        let rate = match matrix_full_rate {
            true => "at full rate",
            false => "at half the rate of f16 sums",
        };
        parts.push(format!(
            "{units} (the kernels of the device layout) add f16 products into f32 {rate}"
        ));
    }
    if let Some(PrefillFamily { kernels, probe_ms: Some([matrices, shared]), .. }) = family {
        let chosen = match kernels {
            PrefillKernels::Cooperative => units,
            PrefillKernels::Tiles => "shared memory",
        };
        parts.push(format!(
            "f16 tile kernels on {chosen} (a probe product of {} x {} by {} rows: {matrices:.3} \
             ms on {units}, {shared:.3} ms in shared memory)",
            ares_vulkan::PROBE_OUT,
            ares_vulkan::PROBE_IN,
            ares_vulkan::PROBE_ROWS
        ));
    }
    if let Some(PrefillFamily {
        kernels,
        matrix_check: MatrixCheck::Checked { f16, int8, tiles, error },
        ..
    }) = &family
    {
        parts.push(check_text(*kernels, *f16, *int8, *tiles, error.as_deref()));
    }
    if !paths.is_empty() {
        parts.push(format!(
            "tile kernels of the file's layout per weight type (a probe product in ms: int8 / \
             f16 / f16 with f16 sums): {}",
            join(paths.iter().map(path_text), ", ")
        ));
    }
    if !tables.is_empty() {
        parts.push(format!(
            "kernels of the device layout above a decode step's rows: {}",
            join(tables.iter().map(table_text), ", ")
        ));
    }
    parts.join("; ")
}

/// What the load's check of the cooperative matrices against the host found: how far each path
/// the device has was from the limit, why a check could not run where one did not, and what
/// serves when one failed.
fn check_text(
    kernels: PrefillKernels,
    f16: Option<MatrixOutcome>,
    int8: Option<MatrixOutcome>,
    tiles: bool,
    error: Option<&str>,
) -> String {
    let found: Vec<(&str, MatrixOutcome)> =
        [("f16", f16), ("int8", int8)].into_iter().filter_map(|(n, o)| Some((n, o?))).collect();
    let mut text = join(found.iter().map(|(name, outcome)| format!("{name} {outcome}")), ", ");
    if let Some(error) = error {
        text.push_str(&format!("; {error}"));
    }
    if found.iter().all(|(_, outcome)| outcome.passed) {
        return format!("cooperative matrices checked at load against the host: {text}");
    }
    let failed = join(found.iter().filter(|(_, o)| !o.passed).map(|(name, _)| *name), ", ");
    // What serves the f16 prompt kernels, said only where the device has them: an int8-only
    // device has no f16 shape, and a device whose f16 passed may still run the tiles, which the
    // probe found faster.
    let served = match f16 {
        Some(outcome) if !outcome.passed && tiles => {
            Some("the prompt kernels run on tiles in shared memory")
        }
        Some(outcome) if !outcome.passed => Some("no f16 prompt kernels"),
        Some(_) if kernels == PrefillKernels::Tiles => {
            Some("the f16 prompt kernels run on tiles in shared memory")
        }
        Some(_) => Some("the f16 prompt kernels run on the matrices"),
        None => None,
    };
    let served = served.map(|text| format!(": {text}")).unwrap_or_default();
    format!(
        "cooperative matrices failed the load's check against the host ({text}); {failed} \
         not used{served}"
    )
}

fn path_name(path: PrefillPath) -> &'static str {
    match path {
        PrefillPath::Int8 => "int8",
        PrefillPath::F16 => "f16",
        PrefillPath::F16Flush => "f16 with f16 sums",
    }
}

fn path_text(choice: &PrefillChoice) -> String {
    let name = format!("{} {}", choice.ty.name(), path_name(choice.path));
    if !choice.measured {
        return format!("{name} (not measured: the kept rule)");
    }
    let ms = |ms: f32| if ms.is_finite() { format!("{ms:.3}") } else { "-".to_owned() };
    let [int8, f16, flushed] = choice.probe_ms;
    let text = format!("{name} ({} / {} / {})", ms(int8), ms(f16), ms(flushed));
    let Some(fp4) = &choice.fp4 else { return text };
    let from = match choice.fp4_from() {
        Some(rows) => format!("FP4 on both sides from {rows} rows"),
        None => "FP4 on both sides no faster".to_owned(),
    };
    let at = Fp4Times::ROWS.iter().zip(&fp4.ms);
    let at = at.map(|(rows, [tiles, fp4])| format!("{fp4:.3} for {tiles:.3} at {rows}"));
    format!("{text}, {from} ({})", join(at, ", "))
}

fn table_text(table: &LayoutSummary) -> String {
    let rows = table.rows.iter().map(|bucket| {
        let up_to = match bucket.up_to_rows {
            u32::MAX => "above".to_owned(),
            rows => format!("to {rows} rows"),
        };
        let (fast, exact) = (&bucket.fast, &bucket.exact);
        let sums = if fast.f32_accumulation { "f32" } else { "f16" };
        let mut text = format!("{} {up_to} ({sums} sums", fast.name);
        if table.measured {
            text.push_str(&format!(", {:.3} ms", fast.probe_ms));
            if !fast.f32_accumulation {
                text.push_str(&format!(", with f32 sums {:.3}", exact.probe_ms));
            }
        }
        text.push(')');
        text
    });
    let measured = if table.measured { "" } else { " (not measured: the kept table)" };
    format!("{} {}{measured}", table.ty.name(), join(rows, ", "))
}

/// The numbers of rows (of 1, 2, 4 and 8) at which a choice takes the other kernel, or "none".
fn rows_taking(other: [bool; 4]) -> String {
    let rows: Vec<String> = [1, 2, 4, 8]
        .iter()
        .zip(other)
        .filter(|(_, other)| *other)
        .map(|(rows, _)| rows.to_string())
        .collect();
    if rows.is_empty() { "none".to_owned() } else { rows.join(", ") }
}

/// The log's line of how the weights of one device were laid out, without its number: how many
/// matrices took the file's layout and how many the device layout, the rows of a decode step and
/// of a prompt group the choice was timed at, how many shapes were probed, and what the weight
/// products of a decode step add up to as chosen and with every matrix in the file's layout.
/// Where nothing was probed (the layouts were fixed, or the products are exact) the line says so.
pub(crate) fn layouts_line(layouts: &LayoutReport) -> String {
    let [file, device] = layouts.matrices;
    let [file_bytes, device_bytes] = layouts.bytes;
    let counts = format!(
        "{file} matrices in the file's layout ({}), {device} in the device layout ({}, {} of \
         it padding)",
        Bytes(file_bytes),
        Bytes(device_bytes),
        Bytes(layouts.padding)
    );
    if layouts.probes.is_empty() {
        return format!("weight layouts: {counts}; none probed (the layouts are fixed)");
    }
    let rows = |n: u32| if n == 1 { "1 row".to_owned() } else { format!("{n} rows") };
    let [file_ms, chosen_ms] = layouts.decode_ms;
    format!(
        "weight layouts: {counts}, chosen by timing both at {} of a decode step and {} of \
         a prompt group in {} shapes; the weight products of a decode step take {chosen_ms:.2} ms \
         as chosen, {file_ms:.2} ms with every matrix in the file's layout",
        rows(layouts.decode_rows),
        rows(layouts.prompt_rows),
        layouts.probes.len(),
    )
}

/// The log's line of the probes behind [`layouts_line`], for whoever compares two loads: per
/// shape the milliseconds of a product in the file's layout and in the device layout, at the
/// rows of a decode step and at those of a prompt group, and the matrices that took each.
pub(crate) fn probes_line(layouts: &LayoutReport) -> String {
    let probes = layouts.probes.iter().map(|p| {
        format!(
            "{} {}x{}: {:.4} / {:.4}, {:.3} / {:.3} ({} / {})",
            p.ty.name(),
            p.n_out,
            p.n_in,
            p.file_ms[0],
            p.device_ms[0],
            p.file_ms[1],
            p.device_ms[1],
            p.matrices[0],
            p.matrices[1]
        )
    });
    format!(
        "weight layouts, probes in {:.0} ms (ms file / device at {} and at {} rows, matrices): {}",
        layouts.probes_time.as_secs_f64() * 1e3,
        layouts.decode_rows,
        layouts.prompt_rows,
        join(probes, "; ")
    )
}

/// The log's line of the kernels that decode each weight once a launch, on one device, without
/// its number: per shape of the file's layout that has them, from how many rows on they multiply
/// it and the times that decided it; `None` where the steps are too narrow for them or no type
/// of the model has them.
pub(crate) fn gangs_line(gangs: &[GangChoice]) -> Option<String> {
    let shapes = gangs.iter().map(|choice| {
        let from = match choice.from_rows {
            Some(rows) => format!("from {rows} rows"),
            None => "never".to_owned(),
        };
        let times = choice
            .measured
            .iter()
            .map(|(rows, tile, gang)| format!("{tile:.3} / {gang:.3} at {rows}"));
        let (ty, n_out, n_in) = (choice.ty.name(), choice.n_out, choice.n_in);
        format!("{ty} {n_out}x{n_in} {from} ({})", join(times, ", "))
    });
    (!gangs.is_empty()).then(|| {
        format!(
            "weights decoded once a step, by blocks that share them, where that is faster (ms of \
             the tile kernel / of these at rows): {}",
            join(shapes, "; ")
        )
    })
}

/// The log's line of what the DFlash drafter's load measured for its matrices in the device
/// layout on one device, without its number: the types whose kernels it measured itself (the
/// model's own are kept), how many shapes the matrices have, and how long the measuring took
/// (not the upload and the rearranging before it).
pub(crate) fn dflash_layouts_line(load: &LayoutLoad) -> String {
    if load.matrices == 0 {
        return "DFlash drafter: all matrices in the file's layout".to_owned();
    }
    let tables = if load.tables.is_empty() {
        "no kernel table of its own (the model's measured every type it has)".to_owned()
    } else {
        format!(
            "kernels of the device layout measured: {}",
            join(load.tables.iter().map(table_text), ", ")
        )
    };
    format!(
        "DFlash drafter: {} matrices in the device layout, {} shapes; {tables}; measured in {:.0} ms",
        load.matrices,
        load.shapes,
        load.took.as_secs_f64() * 1000.0
    )
}

/// The log's line of the experts' decode kernels of one device, without its number: per shape
/// of its layers with two kernels to choose from, which one each number of rows takes and the
/// probe's times (microseconds a layer at 1, 2, 4 and 8 rows); `None` when no shape has two.
pub(crate) fn experts_line(choices: &[(ExpertShape, ExpertChoice)]) -> Option<String> {
    let probed: Vec<String> = choices
        .iter()
        .filter(|(_, c)| !c.measured || c.gate_up_us[0][1] > 0.0 || c.down_us[0][1] > 0.0)
        .map(|(shape, c)| {
            let name = format!("{} / {}", shape.gate_ty.name(), shape.down_ty.name());
            if !c.measured {
                return format!("{name} not measured (the probe failed): the first kernels");
            }
            let times =
                |us: &[[f32; 2]; 4]| join(us.iter().map(|[a, b]| format!("{a:.1} / {b:.1}")), ", ");
            let mut parts = Vec::new();
            if c.gate_up_us[0][1] > 0.0 {
                let second = rows_taking(c.gate_up_w4);
                parts.push(format!(
                    "gate and up in the second shape at rows {second} (first / second: {})",
                    times(&c.gate_up_us)
                ));
            }
            if c.down_us[0][1] > 0.0 {
                let rows = rows_taking(c.down_rows);
                parts.push(format!(
                    "down in rows at rows {rows} (template / rows: {})",
                    times(&c.down_us)
                ));
            }
            format!("{name}: {}", parts.join(", "))
        })
        .collect();
    (!probed.is_empty()).then(|| {
        format!(
            "experts' decode kernels measured (us a layer at 1, 2, 4 and 8 rows): {}",
            probed.join("; ")
        )
    })
}

/// The log's line of the experts' many-row kernels of one device, without its number: per shape the
/// arithmetic that plans of each tile take, and the probe's times of the three; `None` where
/// nothing was measured.
pub(crate) fn expert_rows_line(choices: &[(ExpertShape, Vec<RowsChoice>)]) -> Option<String> {
    const NAMES: [&str; 3] = ["f16 with f32 sums", "f16", "bytes"];
    let shapes: Vec<String> = choices
        .iter()
        .map(|(shape, tiles)| {
            let name = format!("{} / {}", shape.gate_ty.name(), shape.down_ty.name());
            if tiles.is_empty() {
                return format!("{name} not measured (no memory for the probe): {}", NAMES[0]);
            }
            let taken = join(tiles.iter().map(|c| NAMES[c.chosen.min(2)].to_owned()), ", ");
            let times = join(
                tiles.iter().map(|c| join(c.us.iter().map(|us| format!("{us:.0}")), " / ")),
                ", ",
            );
            format!("{name}: {taken} ({times})")
        })
        .collect();
    (!shapes.is_empty()).then(|| {
        format!(
            "experts' many-row kernels measured at items of 8, 16, 32 and 64 rows (us of the probe's \
             layer: {}): {}",
            NAMES.join(" / "),
            shapes.join("; ")
        )
    })
}

/// The log's line of the stream mixers' fused reads of one device, without its number: per
/// shape whose read can run otherwise than in two launches, that it takes the tensor cores, or
/// the step sizes that take one launch and the probe's times (microseconds a read, two
/// launches / one, at 1, 2, 4 and 8 rows); `None` when no shape can.
pub(crate) fn mixer_reads_line(choices: &[(MixerReadShape, ReadChoice)]) -> Option<String> {
    let probed: Vec<String> = choices
        .iter()
        .filter(|(_, c)| c.tiles || c.us.iter().any(|us| us[1] > 0.0))
        .map(|(shape, c)| {
            let inject = shape.inject.map_or(String::new(), |ty| format!(" / {}", ty.name()));
            let name = format!("{}{inject} / {}", shape.down.name(), shape.up.name());
            if c.tiles {
                return format!("{name}: tensor cores");
            }
            let times = join(
                c.us.iter()
                    .zip(READ_ROWS)
                    .filter(|(us, _)| us[1] > 0.0)
                    .map(|([a, b], rows)| format!("{rows}: {a:.1} / {b:.1}")),
                ", ",
            );
            format!("{name}: one launch at rows {} ({times})", rows_taking(c.one_launch))
        })
        .collect();
    (!probed.is_empty()).then(|| {
        format!(
            "stream mixers' fused reads (us a read measured, two launches / one): {}",
            probed.join("; ")
        )
    })
}

#[cfg(test)]
mod tests {
    use ares_core::GgmlType;

    use super::*;

    #[test]
    fn the_line_says_from_how_many_rows_on_weights_are_decoded_once() {
        assert_eq!(gangs_line(&[]), None);
        let gang = |ty, from_rows| GangChoice {
            ty,
            n_out: 19968,
            n_in: 6656,
            path: PrefillPath::Int8,
            measured: vec![(512, 1.8, 1.55), (1024, 3.6, 2.7)],
            from_rows,
        };
        let line = gangs_line(&[gang(GgmlType::IQ3_S, Some(512)), gang(GgmlType::IQ1_S, None)]);
        assert_eq!(
            line.unwrap(),
            "weights decoded once a step, by blocks that share them, where that is faster (ms of \
             the tile kernel / of these at rows): iq3_s 19968x6656 from 512 rows (1.800 / 1.550 at \
             512, 3.600 / 2.700 at 1024); iq1_s 19968x6656 never (1.800 / 1.550 at 512, 3.600 / \
             2.700 at 1024)"
        );
    }

    #[test]
    fn the_line_names_the_rate_and_what_each_type_was_measured_to_take() {
        let measured = PrefillChoice {
            ty: GgmlType::Q4_K,
            measured: true,
            path: PrefillPath::F16Flush,
            probe_ms: [0.92, 1.8, 0.9],
            fp4: None,
        };
        let floats = PrefillChoice {
            ty: GgmlType::BF16,
            measured: true,
            path: PrefillPath::F16,
            probe_ms: [f32::INFINITY, 1.1, 1.12],
            fp4: None,
        };
        let kept = PrefillChoice {
            ty: GgmlType::Q6_K,
            measured: false,
            path: PrefillPath::Int8,
            probe_ms: [0.0; 3],
            fp4: None,
        };
        let line = products_line(false, true, None, &[measured, floats, kept], &[]);
        assert_eq!(
            line,
            "the tensor cores add f16 products into f32 at half the rate of f16 sums (the cap of \
             GeForce cards, which gpu-unlock lifts); tile kernels of the file's layout per weight \
             type (a probe product in ms: int8 / f16 / f16 with f16 sums): q4_K f16 with f16 \
             sums (0.920 / 1.800 / 0.900), bf16 f16 (- / 1.100 / 1.120), q6_K int8 (not \
             measured: the kept rule)"
        );
        assert_eq!(
            products_line(true, true, None, &[], &[]),
            "the tensor cores add f16 products into f32 at full rate"
        );
        // Another vendor's device (on Vulkan) is not told of GeForce cards or gpu-unlock.
        assert_eq!(
            products_line(false, false, None, &[], &[]),
            "the matrix units add f16 products into f32 at half the rate of f16 sums"
        );
        assert_eq!(
            products_line(true, false, None, &[], &[]),
            "the matrix units add f16 products into f32 at full rate"
        );
        // A Vulkan device without matrix units, and one with both families that measured them.
        let tiles = PrefillFamily {
            kernels: PrefillKernels::Tiles,
            probe_ms: None,
            accumulation_ms: Some([2.5, 1.25]),
            matrix_units: false,
            matrix_full_rate: None,
            matrix_check: MatrixCheck::NotChecked,
        };
        assert_eq!(
            products_line(false, false, Some(tiles.clone()), &[], &[]),
            "no matrix units: the tile kernels in shared memory sum f16 products in f16 (flushed \
             to f32 every 64 values), faster than in f32 (a probe product: 2.500 ms with f32 \
             sums, 1.250 ms with f16)"
        );
        let unmeasured = PrefillFamily { accumulation_ms: None, ..tiles.clone() };
        assert_eq!(
            products_line(true, false, Some(unmeasured), &[], &[]),
            "no matrix units: the tile kernels in shared memory sum f16 products in f32"
        );
        let both = PrefillFamily {
            kernels: PrefillKernels::Cooperative,
            probe_ms: Some([0.25, 1.5]),
            accumulation_ms: None,
            matrix_units: true,
            matrix_full_rate: Some(true),
            matrix_check: MatrixCheck::NotChecked,
        };
        assert_eq!(
            products_line(true, true, Some(both), &[], &[]),
            "the tensor cores add f16 products into f32 at full rate; f16 tile kernels on the \
             tensor cores (a probe product of 1024 x 4096 by 256 rows: 0.250 ms on the tensor \
             cores, 1.500 ms in shared memory)"
        );
        // One with both whose tiles measured faster: the rate of the tiles' sums serves the
        // file's layout, the matrix units' own the device layout.
        let tiles_won = PrefillFamily {
            kernels: PrefillKernels::Tiles,
            probe_ms: Some([1.5, 0.25]),
            accumulation_ms: Some([0.25, 0.24]),
            matrix_units: true,
            matrix_full_rate: Some(false),
            matrix_check: MatrixCheck::NotChecked,
        };
        assert_eq!(
            products_line(true, false, Some(tiles_won), &[], &[]),
            "the tile kernels in shared memory sum f16 products in f32, about as fast as in f16 \
             (a probe product: 0.250 ms with f32 sums, 0.240 ms with f16); the matrix units (the \
             kernels of the device layout) add f16 products into f32 at half the rate of f16 \
             sums; f16 tile kernels on shared memory (a probe product of 1024 x 4096 by 256 \
             rows: 1.500 ms on the matrix units, 0.250 ms in shared memory)"
        );
        // One whose matrix units multiply int8 only: it has them, though the tiles take f16.
        let int8_only = PrefillFamily { matrix_units: true, accumulation_ms: None, ..tiles };
        assert_eq!(
            products_line(true, false, Some(int8_only), &[], &[]),
            "the tile kernels in shared memory sum f16 products in f32"
        );
    }

    /// The drafter's load line says which types it measured and how many shapes it has.
    #[test]
    fn the_drafters_layouts_are_told_in_a_line() {
        use ares_gpu::{LayoutBucket, LayoutKernelSummary};
        let kernel =
            |name, probe_ms| LayoutKernelSummary { name, f32_accumulation: true, probe_ms };
        let table = LayoutSummary {
            ty: GgmlType::Q6_K,
            measured: true,
            rows: vec![LayoutBucket {
                up_to_rows: u32::MAX,
                fast: kernel("tile", 0.5),
                exact: kernel("tile", 0.5),
            }],
        };
        let measured = LayoutLoad {
            matrices: 40,
            shapes: 7,
            tables: vec![table],
            took: std::time::Duration::from_millis(63),
        };
        assert_eq!(
            dflash_layouts_line(&measured),
            "DFlash drafter: 40 matrices in the device layout, 7 shapes; kernels of the device \
             layout measured: q6_K tile above (f32 sums, 0.500 ms); measured in 63 ms"
        );
        let kept = LayoutLoad { tables: Vec::new(), ..measured };
        assert_eq!(
            dflash_layouts_line(&kept),
            "DFlash drafter: 40 matrices in the device layout, 7 shapes; no kernel table of its \
             own (the model's measured every type it has); measured in 63 ms"
        );
        // A BF16 drafter, or a device without the layout's kernels: nothing was measured.
        assert_eq!(
            dflash_layouts_line(&LayoutLoad::default()),
            "DFlash drafter: all matrices in the file's layout"
        );
    }

    /// The load log says which layouts the weights got and at which rows the choice was timed.
    #[test]
    fn the_layouts_of_the_weights_are_told_with_the_rows_they_were_timed_at() {
        use ares_model::dense::LayoutProbe;
        let probe = LayoutProbe {
            ty: GgmlType::IQ4_XS,
            n_out: 5120,
            n_in: 5120,
            decode_rows: 1,
            prompt_rows: 256,
            file_ms: [0.2, 1.0],
            device_ms: [0.19, 0.9],
            matrices: [3, 5],
        };
        let measured = LayoutReport {
            probes: vec![probe, probe],
            decode_rows: 1,
            prompt_rows: 256,
            matrices: [37, 471],
            bytes: [1006489600, 8514437120],
            padding: 1 << 20,
            decode_ms: [20.46, 20.36],
            ..LayoutReport::default()
        };
        assert_eq!(
            layouts_line(&measured),
            "weight layouts: 37 matrices in the file's layout (959.9 MiB), 471 in the device \
             layout (7.93 GiB, 1.0 MiB of it padding), chosen by timing both at 1 row of a decode \
             step and 256 rows of a prompt group in 2 shapes; the weight products of a decode \
             step take 20.36 ms as chosen, 20.46 ms with every matrix in the file's layout"
        );
        // The rows are told as they were, whichever a load times a decode step at.
        let wider = LayoutReport { decode_rows: 8, ..measured.clone() };
        assert!(layouts_line(&wider).contains("at 8 rows of a decode step and 256 rows"));
        let fixed = LayoutReport { probes: Vec::new(), ..measured };
        assert_eq!(
            layouts_line(&fixed),
            "weight layouts: 37 matrices in the file's layout (959.9 MiB), 471 in the device \
             layout (7.93 GiB, 1.0 MiB of it padding); none probed (the layouts are fixed)"
        );
    }

    /// The check of the cooperative matrices against the host, passed and failed.
    #[test]
    fn the_check_of_the_matrices_is_told_in_the_line_of_products() {
        let passed = |worst: f32| MatrixOutcome { passed: true, worst };
        let cooperative = PrefillFamily {
            kernels: PrefillKernels::Cooperative,
            probe_ms: None,
            accumulation_ms: None,
            matrix_units: true,
            matrix_full_rate: Some(true),
            matrix_check: MatrixCheck::Checked {
                f16: Some(passed(0.03)),
                int8: Some(passed(0.012)),
                tiles: true,
                error: None,
            },
        };
        assert_eq!(
            products_line(true, false, Some(cooperative.clone()), &[], &[]),
            "the matrix units add f16 products into f32 at full rate; cooperative matrices \
             checked at load against the host: f16 at 3 % of the limit, int8 at 1 % of the limit"
        );
        // A device without the int8 shape is told of the f16 paths alone.
        let f16_only = PrefillFamily {
            matrix_check: MatrixCheck::Checked {
                f16: Some(passed(0.03)),
                int8: None,
                tiles: true,
                error: None,
            },
            ..cooperative.clone()
        };
        assert_eq!(
            products_line(true, false, Some(f16_only), &[], &[]),
            "the matrix units add f16 products into f32 at full rate; cooperative matrices \
             checked at load against the host: f16 at 3 % of the limit"
        );
        // A failed f16 path: the tiles serve where the device has them.
        let failed = |tiles| PrefillFamily {
            kernels: PrefillKernels::Tiles,
            matrix_check: MatrixCheck::Checked {
                f16: Some(MatrixOutcome { passed: false, worst: 8.4 }),
                int8: Some(passed(0.01)),
                tiles,
                error: None,
            },
            matrix_full_rate: None,
            ..cooperative.clone()
        };
        assert_eq!(
            products_line(true, false, Some(failed(true)), &[], &[]),
            "the tile kernels in shared memory sum f16 products in f32; cooperative matrices \
             failed the load's check against the host (f16 at 840 % of the limit, int8 at 1 % \
             of the limit); f16 not used: the prompt kernels run on tiles in shared memory"
        );
        assert!(
            products_line(true, false, Some(failed(false)), &[], &[])
                .ends_with("f16 not used: no f16 prompt kernels")
        );
        // A path whose values were not finite.
        let not_finite = PrefillFamily {
            matrix_check: MatrixCheck::Checked {
                f16: Some(passed(0.03)),
                int8: Some(MatrixOutcome { passed: false, worst: f32::INFINITY }),
                tiles: true,
                error: None,
            },
            ..cooperative.clone()
        };
        assert!(products_line(true, false, Some(not_finite), &[], &[]).ends_with(
            "(f16 at 3 % of the limit, int8 past any limit (a value was not finite, or the run \
             failed)); int8 not used: the f16 prompt kernels run on the matrices"
        ));
        // The text of a check that could not run is in the line.
        let broke = PrefillFamily {
            kernels: PrefillKernels::Tiles,
            matrix_check: MatrixCheck::Checked {
                f16: Some(MatrixOutcome { passed: false, worst: f32::INFINITY }),
                int8: None,
                tiles: true,
                error: Some("the f16 check: vkQueueSubmit failed: ERROR_UNKNOWN".into()),
            },
            ..cooperative.clone()
        };
        assert!(products_line(true, false, Some(broke), &[], &[]).ends_with(
            "(f16 past any limit (a value was not finite, or the run failed); the f16 check: \
             vkQueueSubmit failed: ERROR_UNKNOWN); f16 not used: the prompt kernels run on \
             tiles in shared memory"
        ));
        // A device with no f16 shape whose int8 failed says nothing of the f16 kernels.
        let int8_failed = PrefillFamily {
            kernels: PrefillKernels::Tiles,
            matrix_check: MatrixCheck::Checked {
                f16: None,
                int8: Some(MatrixOutcome { passed: false, worst: 3.0 }),
                tiles: true,
                error: None,
            },
            ..cooperative.clone()
        };
        let line = products_line(true, false, Some(int8_failed), &[], &[]);
        assert!(line.ends_with("(int8 at 300 % of the limit); int8 not used"), "{line}");
        // The f16 path passed and the probe then picked the tiles: the line says the tiles
        // serve, not the matrices.
        let tiles_won = PrefillFamily {
            kernels: PrefillKernels::Tiles,
            matrix_check: MatrixCheck::Checked {
                f16: Some(passed(0.03)),
                int8: Some(MatrixOutcome { passed: false, worst: 3.0 }),
                tiles: true,
                error: None,
            },
            ..cooperative
        };
        let line = products_line(true, false, Some(tiles_won), &[], &[]);
        assert!(
            line.ends_with("int8 not used: the f16 prompt kernels run on tiles in shared memory"),
            "{line}"
        );
    }

    #[test]
    fn the_mixer_reads_line_names_how_each_shape_is_read() {
        let q8 = GgmlType::Q8_0;
        let shape =
            MixerReadShape { hc: 4, n: 2048, rank: 256, down: q8, inject: Some(q8), up: q8 };
        let measured = ReadChoice {
            one_launch: [true, true, true, false],
            us: [[20.2, 19.0], [27.6, 26.1], [34.8, 32.5], [0.0; 2]],
            measured: true,
            tiles: false,
        };
        let k5 = GgmlType::Q5_K;
        let slower = ReadChoice {
            one_launch: [false; 4],
            measured: true,
            us: [[19.1, 20.3], [0.0; 2], [0.0; 2], [0.0; 2]],
            tiles: false,
        };
        let k6 = GgmlType::Q6_K;
        let on_tiles =
            ReadChoice { one_launch: [false; 4], measured: true, us: [[0.0; 2]; 4], tiles: true };
        let head = MixerReadShape { inject: None, ..shape };
        let line = mixer_reads_line(&[
            (shape, measured),
            (MixerReadShape { down: k5, inject: Some(k5), up: k5, ..shape }, slower),
            (head, ReadChoice { measured: true, ..ReadChoice::DEFAULT }),
            (MixerReadShape { down: k6, up: k6, ..head }, on_tiles),
        ])
        .unwrap();
        assert_eq!(
            line,
            "stream mixers' fused reads (us a read measured, two launches / one): \
             q8_0 / q8_0 / q8_0: one launch at rows 1, 2, 4 (1: 20.2 / 19.0, 2: 27.6 / 26.1, \
             4: 34.8 / 32.5); q5_K / q5_K / q5_K: one launch at rows none (1: 19.1 / 20.3); \
             q6_K / q6_K: tensor cores"
        );
        assert_eq!(mixer_reads_line(&[(head, ReadChoice::DEFAULT)]), None);
    }

    #[test]
    fn the_experts_line_names_what_each_shape_with_two_kernels_takes() {
        let shape = |gate_ty, down_ty| ExpertShape {
            n_embd: 2560,
            n_ff: 640,
            n_experts: 512,
            top_k: 10,
            gate_ty,
            down_ty,
            form: ares_cuda::ExpertForm::PLAIN,
        };
        let us = [[40.0, 38.0], [80.0, 79.5], [150.0, 160.0], [300.0, 310.0]];
        let both = ExpertChoice {
            gate_up_w4: [true, false, false, false],
            down_rows: [true, true, true, false],
            measured: true,
            gate_up_us: us,
            down_us: [[50.0, 45.0], [100.0, 90.0], [180.0, 170.0], [330.0, 330.0]],
        };
        let single = ExpertChoice { measured: true, ..ExpertChoice::DEFAULT };
        let choices = [
            (shape(GgmlType::Q4_K, GgmlType::Q5_1), both),
            (shape(GgmlType::IQ2_XXS, GgmlType::Q2_0), single),
            (shape(GgmlType::IQ2_S, GgmlType::Q2_0), ExpertChoice::DEFAULT),
        ];
        assert_eq!(
            experts_line(&choices).unwrap(),
            "experts' decode kernels measured (us a layer at 1, 2, 4 and 8 rows): q4_K / q5_1: \
             gate and up in the second shape at rows 1 (first / second: 40.0 / 38.0, 80.0 / \
             79.5, 150.0 / 160.0, 300.0 / 310.0), down in rows at rows 1, 2, 4 (template / rows: \
             50.0 / 45.0, 100.0 / 90.0, 180.0 / 170.0, 330.0 / 330.0); iq2_s / q2_0 not measured (the probe \
             failed): the first kernels"
        );
        assert_eq!(experts_line(&choices[1..2]), None);
    }

    #[test]
    fn the_many_row_line_names_the_arithmetic_of_each_tile() {
        let shape = ExpertShape {
            n_embd: 2048,
            n_ff: 512,
            n_experts: 256,
            top_k: 8,
            gate_ty: GgmlType::IQ3_S,
            down_ty: GgmlType::Q6_K,
            form: ares_cuda::ExpertForm::PLAIN,
        };
        let tiles = vec![
            RowsChoice { us: [100.0, 80.4, 90.0], chosen: 1 },
            RowsChoice { us: [300.0, 200.0, 150.0], chosen: 2 },
        ];
        assert_eq!(
            expert_rows_line(&[(shape, tiles), (shape, Vec::new())]).unwrap(),
            "experts' many-row kernels measured at items of 8, 16, 32 and 64 rows (us of the probe's \
             layer: f16 with f32 sums / f16 / bytes): iq3_s / q6_K: f16, bytes (100 / 80 / 90, \
             300 / 200 / 150); iq3_s / q6_K not measured (no memory for the probe): f16 with f32 sums"
        );
        assert_eq!(expert_rows_line(&[]), None);
    }
}
