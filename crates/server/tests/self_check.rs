//! `ares --self-check` as a user runs it, on a machine without a GPU and
//! without models: it reports what it found, names the files to download,
//! and writes its three files. The driver library and Vulkan's drivers are
//! pointed at nothing, so that no GPU is asked even where there is one.
//! `docs/user/self-check.md` has the layout the test reads.

use std::path::Path;
use std::process::Output;

use serde_json::Value;

mod common;

fn self_check(args: &[&str]) -> Output {
    common::process::ares()
        .args(args)
        .env("ARES_LIBCUDA", "/nonexistent/libcuda.so.1")
        .env("VK_DRIVER_FILES", "/nonexistent/icd.json")
        .env("VK_ICD_FILENAMES", "/nonexistent/icd.json")
        .output()
        .unwrap()
}

#[test]
fn a_machine_without_gpus_and_models_gets_a_report_that_says_so() {
    let dir = common::scratch("self-check-empty");
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("notes.gguf"), b"not a model").unwrap();
    let out = dir.join("report.json");
    let output = self_check(&[
        "--self-check",
        "quick",
        "--self-check-models",
        models.to_str().unwrap(),
        "--self-check-out",
        out.to_str().unwrap(),
        "--ram",
        "4G",
        "--models-dir",
        dir.join("by-name").to_str().unwrap(),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("self-check: Qwen3.5 0.8B: not found"), "{stderr}");
    // A models directory that is not there is not searched, and without a device nothing is fetched.
    assert!(stderr.contains(&format!("self-check: looking in {} and below", models.display())));
    assert!(!stderr.contains("fetched into the models directory"), "{stderr}");
    assert!(!dir.join("by-name").exists());

    let report: Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).expect("a JSON report");
    assert_eq!(report["schema"], 1);
    assert_eq!(report["kind"], "ares-self-check");
    assert_eq!(report["mode"], "quick");
    assert_eq!(report["result"], "incomplete");
    assert!(report["step"].is_null(), "{}", report["step"]);
    assert_eq!(report["settings"]["ram_bytes"], 4u64 << 30);
    assert!(report["settings"]["models_dir"].as_str().unwrap().ends_with("by-name"));
    assert!(report["machine"]["cuda"]["error"].is_string(), "{}", report["machine"]["cuda"]);
    assert!(report["machine"]["cpu"]["threads"].as_u64().unwrap() >= 1);
    assert!(report["machine"]["ram"]["total_bytes"].as_u64().unwrap() > 0);
    assert_eq!(report["models"].as_array().unwrap().len(), 5);
    assert_eq!(report["models"][4]["role"], "qwen4");
    assert_eq!(report["models"][0]["role"], "small");
    assert_eq!(report["models"][0]["download"], "Qwen3.5-0.8B-Q4_K_M.gguf");
    // A model by name has no file to take where no quant is recommended.
    assert!(report["models"][1]["download"].is_null(), "{}", report["models"][1]);
    // Without a GPU no quant runs here, and it says so; nothing is fetched to find out.
    let recommended = report["recommendations"].as_array().unwrap();
    assert_eq!(recommended.len(), 4);
    assert_eq!(recommended[0]["model"], "qwen3.8-27b");
    assert!(recommended.iter().any(|found| found["model"] == "muse-glimmer"), "{recommended:?}");
    assert!(recommended.iter().all(|found| found["quant"].is_null()), "{recommended:?}");
    assert!(recommended.iter().all(|found| found["why"].is_string()), "{recommended:?}");
    assert!(report["passed_over"][0].as_str().unwrap().contains("notes.gguf"));
    let correctness = report["correctness"].as_array().unwrap();
    assert!(correctness.iter().all(|c| c["status"] == "skipped"), "{correctness:?}");
    for run in report["benchmarks"].as_array().unwrap() {
        let skipped = run["skipped"].as_str().unwrap();
        assert!(skipped.starts_with("not found: "), "{run}");
        // The 0.8B names its file; the others, no quant that is recommended on a machine like this.
        assert!(
            skipped.contains("download Qwen3.5-0.8B-Q4_K_M.gguf")
                || skipped.contains("no quant of "),
            "{run}"
        );
    }

    // The summary is printed and written beside the report, the log too.
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("### Ares self-check (quick): incomplete"), "{stdout}");
    let summary = std::fs::read_to_string(out.with_extension("md")).unwrap();
    assert_eq!(summary, stdout);
    assert!(summary.contains("| CUDA | not available: "), "{summary}");
    assert!(summary.contains("| qwen3.8-27b | none | "), "{summary}");
    assert!(Path::new(&out.with_extension("log")).is_file());
}

#[test]
fn a_report_that_cannot_be_written_fails_before_the_check_runs() {
    let dir = common::scratch("self-check-unwritable");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("missing").join("report.json");
    let output = self_check(&[
        "--self-check",
        "quick",
        "--self-check-models",
        dir.to_str().unwrap(),
        "--self-check-out",
        out.to_str().unwrap(),
        "--log-file",
        dir.join("check.log").to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(&format!("error: cannot write {}", out.display())), "{stderr}");
    // It stopped at its first write, before it asked a driver or looked for models.
    assert!(!stderr.contains("self-check: the models"), "{stderr}");
}

#[test]
fn the_self_check_refuses_an_option_that_changes_its_settings() {
    let output = self_check(&["--self-check", "quick", "--context", "4096"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("the self-check runs fixed settings"), "{stderr}");
}
