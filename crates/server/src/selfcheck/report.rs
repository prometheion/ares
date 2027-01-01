//! The summary of a report: Markdown to paste into a GitHub issue, the main
//! facts and the medians of the scenarios. The JSON file has the rest.

use std::fmt::Write;

use super::bench::Measure;
use super::machine::passed_over;
use super::{Report, Scenario};

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30))
}

fn rate(bytes_per_second: f64) -> String {
    if bytes_per_second >= 1e9 {
        format!("{:.2} GB/s", bytes_per_second / 1e9)
    } else {
        format!("{:.0} MB/s", bytes_per_second / 1e6)
    }
}

fn tb(bytes: u64) -> String {
    format!("{:.1} TB", bytes as f64 / 1e12)
}

fn or_dash<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

fn yes(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

/// The Markdown summary of `report`.
pub(super) fn summary(report: &Report) -> String {
    let mut s = String::new();
    let m = &report.machine;
    let _ = writeln!(s, "### Ares self-check ({}): {}\n", report.mode.name(), report.result);
    let _ = writeln!(
        s,
        "`{}` · {} · {:.0} s · report schema {}\n",
        report.ares.info, report.started, report.seconds, report.schema
    );
    if let Some(step) = &report.step {
        let _ = writeln!(
            s,
            "**The check did not finish.** It was at: {step}. What follows is what it had \
             found until then.\n"
        );
    } else if report.result == "incomplete" {
        let kernels = (report.kernels.iter())
            .filter(|k| k.status == "passed" && k.not_used.is_none())
            .count();
        let _ = writeln!(
            s,
            "**Incomplete:** no model ran against the CPU reference (see the correctness \
             table), so only the machine and the kernels were checked ({kernels} devices' \
             kernels passed).\n"
        );
    }
    for problem in &report.problems {
        let _ = writeln!(s, "- **Problem:** {problem}");
    }
    if !report.problems.is_empty() {
        s.push('\n');
    }

    // Where the models were looked for.
    let mut places = report.settings.places.clone();
    places.extend(report.settings.models_dir.clone());
    if !places.is_empty() {
        let _ = writeln!(s, "Models were looked for in {} and below.\n", places.join(", "));
    }

    // The machine.
    let f = &m.cpu.features;
    let _ = writeln!(s, "| Machine | |\n| --- | --- |");
    let _ = writeln!(
        s,
        "| OS | {} (kernel {}, {}) |",
        or_dash(m.os.name.as_deref()),
        or_dash(m.os.kernel.as_deref()),
        m.os.arch
    );
    let _ = writeln!(
        s,
        "| CPU | {}, {} cores, {} threads; AVX2 {}, AVX-VNNI {}, AVX-512 {}, AVX-512 VNNI {} |",
        or_dash(m.cpu.model.as_deref()),
        or_dash(m.cpu.cores),
        m.cpu.threads,
        yes(f.avx2),
        yes(f.avx_vnni),
        yes(f.avx512f),
        yes(f.avx512_vnni)
    );
    let _ = writeln!(
        s,
        "| RAM | {} ({} available at the start){} |",
        or_dash(m.ram.total_bytes.map(gib)),
        or_dash(m.ram.available_bytes.map(gib)),
        m.ram.limit_bytes.map(|l| format!(", `--ram` {}", gib(l))).unwrap_or_default()
    );
    let _ = writeln!(
        s,
        "| CUDA | {} |",
        match &m.cuda.error {
            Some(error) => format!("not available: {error}"),
            None => format!(
                "driver {} (CUDA {}){}, build runs {}",
                or_dash(m.cuda.kernel_module.as_deref()),
                or_dash(m.cuda.driver_api.as_deref()),
                m.cuda.library.as_ref().map(|l| format!(", library `{l}`")).unwrap_or_default(),
                m.cuda.built_classes.join(", ")
            ),
        }
    );
    if let Some(hip) = &m.hip {
        let _ = writeln!(
            s,
            "| HIP | {} |",
            match &hip.error {
                Some(error) => format!("not available: {error}"),
                None => format!(
                    "ROCm's HIP {}{}, build runs {}",
                    or_dash(hip.driver_api.as_deref()),
                    hip.library.as_ref().map(|l| format!(", library `{l}`")).unwrap_or_default(),
                    hip.built_classes.join(", ")
                ),
            }
        );
    }
    let _ = writeln!(
        s,
        "| Vulkan | {} |",
        match &m.vulkan.error {
            Some(error) => format!("not available: {error}"),
            None => format!("{} device(s)", m.vulkan.devices.len()),
        }
    );
    for drive in report.drive.iter().chain(&report.copies) {
        let _ = writeln!(
            s,
            "| Drive | {} ({}, {}{}): {} in order, {} at random (1 MiB, 4 threads){} |",
            or_dash(drive.model.as_deref()),
            or_dash(drive.device.as_deref()),
            or_dash(drive.filesystem.as_deref()),
            if drive.rotational == Some(true) { ", rotational" } else { "" },
            or_dash(drive.sequential.as_ref().map(|r| rate(r.bytes_per_second))),
            or_dash(drive.random.as_ref().map(|r| rate(r.bytes_per_second))),
            match (&drive.error, drive.direct_io) {
                (Some(error), _) => format!("; {error}"),
                (None, false) => "; through the page cache".to_owned(),
                (None, true) => String::new(),
            }
        );
        match (&drive.wear, &drive.wear_error) {
            (Some(wear), _) => {
                let _ = writeln!(
                    s,
                    "| Drive wear | {} % of its rated endurance used, {} written over its life, {} \
                     % spare (threshold {} %), {} hours on{} |",
                    wear.used_percent,
                    tb(wear.written_bytes),
                    wear.spare_percent,
                    wear.spare_threshold_percent,
                    wear.power_on_hours,
                    match wear.critical_warning {
                        0 => String::new(),
                        bits => format!("; critical warning {bits:#04x}"),
                    }
                );
            }
            (None, Some(why)) => {
                let _ = writeln!(s, "| Drive wear | not read: {why} |");
            }
            (None, None) => {}
        }
    }
    if let Some(together) = &report.together {
        let _ = writeln!(
            s,
            "| Drives together | {} at random, all read at once ({} threads) |",
            rate(together.bytes_per_second),
            together.threads
        );
    }
    s.push('\n');

    // The models by name.
    if !report.recommendations.is_empty() {
        let _ = writeln!(s, "| Model by name | Recommended here | Why |\n| --- | --- | --- |");
        for found in &report.recommendations {
            let quant = found.quant.unwrap_or("none");
            let _ = writeln!(s, "| {} | {quant} | {} |", found.model, found.why);
        }
        s.push('\n');
    }

    // The GPUs.
    let hip_devices = m.hip.as_ref().map_or(0, |hip| hip.devices.len());
    if !m.cuda.devices.is_empty() || hip_devices > 0 || !m.vulkan.devices.is_empty() {
        let _ = writeln!(s, "| GPU | Backend | Class | VRAM | PCIe | Display | Runs |");
        let _ = writeln!(s, "| --- | --- | --- | --- | --- | --- | --- |");
        let hip = m.hip.iter().flat_map(|hip| hip.devices.iter().map(|d| ("HIP", d)));
        for (backend, d) in m.cuda.devices.iter().map(|d| ("CUDA", d)).chain(hip) {
            let _ = writeln!(
                s,
                "| {}: {} | {backend} | {} ({}) | {} | {} | {} | {} |",
                d.ordinal,
                d.name,
                d.class,
                d.compute_capability,
                gib(d.vram_bytes),
                or_dash(d.pcie.as_ref().map(|p| match (&p.max_speed, p.max_width) {
                    (Some(speed), Some(width)) => {
                        format!("{} x{} (at most {speed} x{width})", p.speed, p.width)
                    }
                    _ => format!("{} x{}", p.speed, p.width),
                })),
                or_dash(d.display.map(yes)),
                if d.runs { "yes" } else { "refused" }
            );
        }
        let listed = m.vulkan.listed(report.settings.devices.as_deref());
        for d in &m.vulkan.devices {
            let _ = writeln!(
                s,
                "| {}: {} | Vulkan {} | {} {} | {} | {} | | {} |",
                d.ordinal,
                d.name,
                d.api_version,
                d.vendor,
                d.kind,
                gib(d.vram_bytes),
                or_dash(d.pci.as_deref()),
                {
                    let runs = if d.unusable.is_some() {
                        "no"
                    } else if d.quantized_unsupported.is_some()
                        || d.attention_unsupported.is_some()
                        || d.sampler_unsupported.is_some()
                    {
                        "refused"
                    } else {
                        "yes"
                    };
                    let runs = match passed_over(d, &listed) {
                        Some(_) => format!("{runs}; not used: a discrete GPU is beside it"),
                        None => runs.to_owned(),
                    };
                    match (d.cuda_ordinal, d.hip_ordinal) {
                        (Some(o), _) => format!("{runs}; is CUDA {o}"),
                        (None, Some(o)) => format!("{runs}; is HIP {o}"),
                        (None, None) => runs,
                    }
                },
            );
        }
        for d in m.hip.iter().flat_map(|hip| &hip.devices) {
            if let Some(visible) = d.visible_vram_bytes.filter(|bytes| *bytes < d.vram_bytes) {
                let _ = writeln!(
                    s,
                    "\nHIP {}: the processor reaches {} MiB of its memory (Resizable BAR is off).",
                    d.ordinal,
                    visible >> 20
                );
            }
        }
        let links: Vec<String> = m
            .cuda
            .links
            .iter()
            .chain(m.hip.iter().flat_map(|hip| &hip.links))
            .map(|l| format!("{} → {} {}", l.from, l.to, if l.peer_access { "yes" } else { "no" }))
            .collect();
        if !links.is_empty() {
            let _ = writeln!(s, "\nPeer access: {}", links.join(", "));
        }
        s.push('\n');
    }

    // The kernel check: the devices the server serves on count, the others are kept apart.
    let (used, apart): (Vec<_>, Vec<_>) = report.kernels.iter().partition(|k| k.not_used.is_none());
    kernel_table(&mut s, "Kernels (decode, against the CPU)", &used);
    kernel_table(&mut s, "Not used by the server (kept apart: no part of the result)", &apart);

    // The correctness run.
    let _ = writeln!(
        s,
        "| Correctness (the small model against the CPU reference) | Result | Tokens |"
    );
    let _ = writeln!(s, "| --- | --- | --- |");
    for c in &report.correctness {
        let tokens = c.judged.as_ref().map_or(String::new(), |j| {
            format!(
                "{}/{} the reference's best, {} near ties, worst {:.2} nats",
                j.agree,
                j.tokens,
                j.near_ties,
                j.worst_difference.max(j.worst_gap)
            )
        });
        let _ = writeln!(
            s,
            "| {} {:?}{} {} | {}{} | {} |",
            c.backend,
            c.devices,
            if c.names.is_empty() { String::new() } else { format!(" ({})", c.names.join(", ")) },
            c.placement,
            c.status,
            c.reason.as_ref().map(|r| format!(": {r}")).unwrap_or_default(),
            tokens
        );
    }
    s.push('\n');

    // The scenarios.
    for run in &report.benchmarks {
        let Some(file) = &run.file else {
            let _ = writeln!(
                s,
                "**{}**: {}",
                run.name,
                run.skipped.as_deref().unwrap_or("did not run")
            );
            // Why each file did not load.
            for attempt in &run.attempts {
                let _ = writeln!(s, "- {attempt}");
            }
            s.push('\n');
            continue;
        };
        let name = std::path::Path::new(file)
            .file_name()
            .map_or(file.clone(), |n| n.to_string_lossy().into_owned());
        let vram: Vec<String> =
            run.vram.iter().map(|d| format!("{}: {}", d.ordinal, gib(d.bytes))).collect();
        let _ = writeln!(
            s,
            "**{}** (`{name}`): loaded in {:.1} s, unloaded in {:.1} s; VRAM {}",
            run.name,
            run.load_seconds.unwrap_or(0.0),
            run.unload_seconds.unwrap_or(0.0),
            if vram.is_empty() { "-".to_owned() } else { vram.join(", ") }
        );
        let _ = writeln!(s, "\n| Scenario | Cells | Result |\n| --- | --- | --- |");
        for scenario in &run.scenarios {
            let _ =
                writeln!(s, "| {} | {} | {} |", label(scenario), cells(scenario), result(scenario));
        }
        for exact in &run.drafts_exact {
            if !exact.same_tokens {
                let _ = writeln!(
                    s,
                    "\nDecode at {}: the reply with drafts differs from the one without.",
                    exact.size
                );
            }
        }
        s.push('\n');
    }
    let _ = writeln!(
        s,
        "The JSON file has every number; the scenarios are in `docs/user/self-check.md`."
    );
    s
}

/// The kernel results of `checks` as a table under `title`; nothing where there are none. A device
/// that is not used says why in its row.
fn kernel_table(s: &mut String, title: &str, checks: &[&super::kernels::KernelCheck]) {
    if checks.is_empty() {
        return;
    }
    let _ = writeln!(s, "| {title} | Result | Types |");
    let _ = writeln!(s, "| --- | --- | --- |");
    for k in checks {
        let passed = k.types.iter().filter(|t| t.passed).count();
        let types = if k.types.is_empty() {
            String::new()
        } else {
            let non_finite: usize = k.types.iter().map(|t| t.non_finite).sum();
            format!(
                "{passed}/{} passed, worst {:.1e} of the emulation{}",
                k.types.len(),
                k.types.iter().map(|t| t.tight).fold(0.0, super::kernels::worse),
                if non_finite > 0 {
                    format!(", {non_finite} outputs not a number")
                } else {
                    String::new()
                }
            )
        };
        let _ = writeln!(
            s,
            "| {} {}: {} | {}{} | {} |",
            k.backend,
            k.device,
            k.name,
            k.status,
            k.reason.as_ref().map(|r| format!(": {r}")).unwrap_or_default(),
            types
        );
    }
    s.push('\n');
}

fn label(scenario: &Scenario) -> String {
    match (scenario.kind, scenario.drafts) {
        ("decode", Some(true)) => format!("decode at {}, with drafts", scenario.size),
        ("decode", _) => format!("decode at {}, without drafts", scenario.size),
        ("prefill", _) => format!("prefill of {}", scenario.size),
        ("agent-turn", _) => format!("agent turn after {}", scenario.size),
        (other, _) => other.to_owned(),
    }
}

fn cells(scenario: &Scenario) -> String {
    scenario.runs.first().map_or_else(|| "-".to_owned(), |m: &Measure| m.cells().to_string())
}

fn result(scenario: &Scenario) -> String {
    if let Some(error) = &scenario.error {
        return format!("failed: {error}");
    }
    if let Some(why) = &scenario.skipped {
        return format!("skipped: {why}");
    }
    let runs = scenario.runs.len();
    let of = if runs > 1 { format!(" (median of {runs})") } else { String::new() };
    match scenario.kind {
        "decode" => {
            let speed = scenario.median(|m| m.tokens_per_second);
            let mut text = format!("{:.1} tokens/s{of}", speed.unwrap_or(0.0));
            let proposed: u64 = scenario.runs.iter().filter_map(|m| m.drafts_proposed).sum();
            let accepted: u64 = scenario.runs.iter().filter_map(|m| m.drafts_accepted).sum();
            if proposed > 0 {
                let _ = write!(text, ", {accepted} of {proposed} drafts accepted");
            }
            text
        }
        "prefill" => {
            format!("{:.0} tokens/s{of}", scenario.median(|m| m.prompt_per_second).unwrap_or(0.0))
        }
        "agent-turn" => format!(
            "first token after {:.0} ms from the cache ({:.0} cached, {:.0} computed), {:.0} ms \
             without{of}",
            scenario.median(|m| Some(m.prompt_ms)).unwrap_or(0.0),
            scenario.median(|m| Some(m.cached_tokens as f64)).unwrap_or(0.0),
            scenario.median(|m| Some(m.prompt_tokens as f64)).unwrap_or(0.0),
            scenario.median_cold(|m| Some(m.prompt_ms)).unwrap_or(0.0),
        ),
        _ => String::new(),
    }
}
