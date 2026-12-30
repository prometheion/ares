//! The `ares` binary as an operator runs it, as far as that needs no GPU:
//! flags, the refusals of a start that cannot work, and a preset file served
//! before any model is loaded. `tests/gpu/real.rs` serves a model.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Output;
use std::time::Duration;

use ares_gguf::GgufBuilder;
use ares_model::synthetic::nemochonk::{Holds, Synthetic};
use common::process::Server;
use serde_json::json;

mod common;

/// How long a server may take for anything before a test fails.
const LIMIT: Duration = Duration::from_secs(60);

fn ares(args: &[&str]) -> Output {
    common::process::ares().args(args).output().unwrap()
}

/// `ares` with `args`, on a port of its own, once it listens.
fn serve(args: &[&str]) -> Server {
    let mut command = common::process::ares();
    command.args(["--port", "0"]).args(args);
    Server::start(command, LIMIT)
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn scratch(name: &str) -> PathBuf {
    common::scratch(&format!("binary-{name}"))
}

/// A model file of an architecture nobody implements.
fn toy_model(dir: &str) -> PathBuf {
    let path = scratch(dir).join("toy.gguf");
    GgufBuilder::new()
        .str("general.architecture", "toy")
        .tensor_f32("w", &[4], &[1.0, 2.0, 3.0, 4.0])
        .write(&path)
        .unwrap();
    path
}

#[test]
fn help_prints_every_option_and_exits_cleanly() {
    let output = ares(&["--help"]);
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    for flag in [
        "--host",
        "--port",
        "--model",
        "--devices",
        "--split",
        "--shares",
        "--context",
        "--parallel",
        "--kv",
        "--drafters",
        "--window",
        "--draft-vocab",
        "--chat-var",
        "--reasoning",
        "--reasoning-format",
        "--reasoning-effort",
        "--reasoning-preserve",
        "--temperature",
        "--top-k",
        "--top-p",
        "--min-p",
        "--typical-p",
        "--top-n-sigma",
        "--xtc-probability",
        "--xtc-threshold",
        "--dynatemp-range",
        "--dynatemp-exponent",
        "--repeat-penalty",
        "--presence-penalty",
        "--frequency-penalty",
        "--repeat-last-n",
        "--dry-multiplier",
        "--dry-base",
        "--dry-allowed-length",
        "--dry-penalty-last-n",
        "--dry-sequence-breakers",
        "--mirostat",
        "--mirostat-tau",
        "--mirostat-eta",
        "--samplers",
        "--seed",
        "--max-tokens",
        "--max-tokens-limit",
        "--help",
    ] {
        assert!(stdout.contains(flag), "{flag} is documented:\n{stdout}");
    }
    assert!(output.stderr.is_empty(), "no log noise for --help");
}

#[test]
fn help_json_gives_every_option_as_data() {
    let output = ares(&["--help-json"]);
    assert!(output.status.success());
    assert!(output.stderr.is_empty(), "no log noise for --help-json");
    let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(document["ares"], ares_server::BUILD_INFO);
    let architectures: Vec<&str> = document["architectures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert_eq!(architectures, ["qwen35", "qwen4exp", "muse-glimmer", "nemochonk"]);
    assert_eq!(
        architectures,
        ares_server::load::architectures().collect::<Vec<_>>(),
        "the loader's order"
    );
    let options = document["options"].as_array().unwrap();
    assert_eq!(options.len(), ares_server::options::OPTIONS.len(), "the help's options, all");
    let of = |flag: &str| {
        options.iter().find(|option| option["flag"] == flag).unwrap_or_else(|| panic!("{flag}"))
    };
    // A number of the model, with its default as the help states it.
    let context = of("--context");
    assert_eq!(context["key"], "context");
    assert_eq!(context["env"], "ARES_CONTEXT");
    assert_eq!(
        (context["kind"].as_str(), context["scope"].as_str()),
        (Some("number"), Some("model"))
    );
    assert_eq!(context["value"], "<TOKENS>");
    assert!(
        context["default"]
            .as_str()
            .unwrap()
            .starts_with("the smaller of the model's default context")
    );
    assert_eq!(context["group"], "Sequence state.");
    assert!(context["help"].as_str().unwrap().contains("Tokens of sequence state"));
    // A choice, a size, a switch with the spelling that switches it off.
    assert_eq!(of("--split")["kind"], "choice");
    assert_eq!(of("--split")["choices"], json!(["single", "tensor", "layer"]));
    assert_eq!(of("--mmproj-weights")["choices"], json!(["ram", "vram"]));
    assert_eq!(of("--ram")["kind"], "size");
    let preserve = of("--reasoning-preserve");
    assert_eq!(preserve["kind"], "switch");
    assert_eq!(preserve["off"], "--no-reasoning-preserve");
    assert_eq!(preserve["value"], serde_json::Value::Null);
    assert_eq!(of("--temperature")["kind"], "number");
    assert_eq!(of("--samplers")["kind"], "list");
    // A server's option, and one of the command line alone, which has no key in a file.
    assert_eq!(
        (of("--port")["scope"].as_str(), of("--port")["default"].as_str()),
        (Some("server"), Some("8000"))
    );
    let config = of("--config");
    assert_eq!(config["scope"], "command");
    assert_eq!(
        (&config["key"], &config["env"]),
        (&serde_json::Value::Null, &serde_json::Value::Null)
    );
    assert_eq!(of("--help-json")["scope"], "command");
    assert_eq!(of("--check-preset")["kind"], "path");
    // The keys only a preset file has, which no option row names.
    let keys: Vec<&str> = document["preset_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key["key"].as_str().unwrap())
        .collect();
    assert_eq!(keys, ["aliases", "load-on-startup", "idle-unload"]);
}

/// The preset file `text` in a directory of the test `name`, with the model files it names
/// there.
fn preset(name: &str, text: &str) -> PathBuf {
    let dir = scratch(name);
    host_model_in(&dir, "host.gguf");
    let toy = dir.join("toy.gguf");
    GgufBuilder::new()
        .str("general.architecture", "toy")
        .tensor_f32("w", &[4], &[1.0, 2.0, 3.0, 4.0])
        .write(&toy)
        .unwrap();
    let file = dir.join("preset.ini");
    std::fs::write(&file, text.replace("DIR", dir.to_str().unwrap())).unwrap();
    file
}

fn host_model_in(dir: &std::path::Path, name: &str) {
    GgufBuilder::new()
        .str("general.architecture", "ares-host")
        .tensor_f32("w", &[1], &[0.0])
        .write(dir.join(name))
        .unwrap();
}

#[test]
fn check_preset_says_ok_for_a_preset_the_server_would_start_on() {
    let file = preset("check-ok", "[*]\nram = 4G\n[a]\nmodel = DIR/host.gguf\ncontext = 4096\n");
    let output = ares(&["--check-preset", file.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        format!("{}: ok, 1 model\n", file.display())
    );
    // The options of the command line are those a start would get.
    let output = ares(&["--check-preset", file.to_str().unwrap(), "--context", "0"]);
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
}

/// A projector by name that is still to be fetched keeps nothing else from being checked.
#[test]
fn check_preset_checks_a_model_whose_projector_is_not_there_yet() {
    let file = preset(
        "check-projector",
        "[*]\nmodels-dir = DIR/models\nmmproj = mistral-5-nano\nimage-max-tokens = 512\n\
         [good]\nmodel = DIR/host.gguf\n[bad]\nmodel = DIR/toy.gguf\n\
         [other]\nmodel = DIR/qwen.gguf\n",
    );
    let qwen = GgufBuilder::new().str("general.architecture", "qwen35");
    qwen.tensor_f32("w", &[1], &[0.0]).write(file.with_file_name("qwen.gguf")).unwrap();
    let output = ares(&["--check-preset", file.to_str().unwrap()]);
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(1), "{said}");
    assert_eq!(said.lines().count(), 2, "{said}");
    assert!(said.contains("[bad]") && said.contains("architecture 'toy'"), "{said}");
    // Nor from being held to the projector, though it is not there.
    assert!(said.contains("[other]") && said.contains("the projector of Mistral 5 Nano"), "{said}");
}

#[test]
fn check_preset_names_every_problem_with_its_section_and_exits_with_1() {
    let file = preset(
        "check-bad",
        "[*]\n\
         [one]\nmodel = DIR/host.gguf\nspeed = 3\n\
         [two]\nmodel = DIR/missing.gguf\n\
         [three]\nmodel = DIR/toy.gguf\n\
         [four]\nmodel = DIR/host.gguf\ncontext = lots\n\
         [five]\nmodel = DIR/host.gguf\n",
    );
    let output = ares(&["--check-preset", file.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(output.stdout.is_empty());
    let said = stderr(&output);
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(lines.len(), 4, "a line for every problem:\n{said}");
    let name = file.display().to_string();
    assert!(lines[0].starts_with(&format!("{name}:4: ")) && lines[0].contains("speed"), "{said}");
    assert!(
        lines[1].starts_with(&format!("{name}:6: ")) && lines[1].contains("missing.gguf"),
        "{said}"
    );
    assert!(
        lines[2].starts_with(&format!("{name}:11: ")) && lines[2].contains("context"),
        "{said}"
    );
    // What the file's metadata says is checked for the sections that read.
    assert!(
        lines[3].starts_with(&format!("{name}: [three]: "))
            && lines[3].contains("architecture 'toy'"),
        "{said}"
    );
}

#[test]
fn check_preset_is_a_mode_of_its_own() {
    let file = preset("check-modes", "[a]\nmodel = DIR/host.gguf\n");
    let at = file.to_str().unwrap();
    for args in [
        vec!["--check-preset", at, "--models-preset", at],
        vec!["--check-preset", at, "--model", "x.gguf"],
        vec!["--check-preset", at, "--self-check", "quick"],
        vec!["--check-preset", at, "--check-preset", at],
    ] {
        let output = ares(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {}", stderr(&output));
    }
    let output = ares(&["--check-preset", "/nowhere/preset.ini"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("cannot read the preset file"), "{}", stderr(&output));
}

#[test]
fn version_prints_what_the_binary_is_and_exits_cleanly() {
    for flag in ["--version", "-V"] {
        let output = ares(&[flag]);
        assert!(output.status.success(), "{flag}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert_eq!(stdout, format!("{}\n", ares_server::BUILD_INFO), "{flag}");
        // A release names its tag, any other build its commit; never the version alone.
        let name = stdout.strip_prefix("ares ").unwrap().split_once(" (").unwrap().0;
        assert_ne!(name, env!("CARGO_PKG_VERSION"), "{stdout}");
        assert!(output.stderr.is_empty(), "no log noise for {flag}");
    }
}

#[test]
fn a_mistyped_flag_is_named_and_exits_with_2() {
    let output = ares(&["--prot", "80"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr(&output);
    assert!(stderr.contains("unknown option '--prot'") && stderr.contains("--help"), "{stderr}");
    assert!(output.stdout.is_empty());

    let output = ares(&["--model", "m.gguf", "--split", "diagonal"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(self::stderr(&output).contains("'diagonal' is not single, tensor or layer"));
}

#[test]
fn without_a_model_there_is_nothing_to_serve() {
    let output = ares(&["--port", "0"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr(&output);
    assert!(stderr.contains("nothing to serve") && stderr.contains("--model"), "{stderr}");
}

#[test]
fn a_model_that_cannot_be_opened_stops_the_start_with_the_reason() {
    let dir = scratch("bad-model");
    let missing = dir.join("missing.gguf");
    let output = ares(&["--port", "0", "--model", missing.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = stderr(&output);
    assert!(
        stderr.contains("cannot open the model") && stderr.contains("missing.gguf"),
        "{stderr}"
    );

    let garbage = dir.join("garbage.gguf");
    std::fs::write(&garbage, b"this is not a model file at all").unwrap();
    let output = ares(&["--port", "0", "--model", garbage.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(self::stderr(&output).contains("not a GGUF file"));

    // The log for people says it once, as its last line; the full one also says that the model
    // failed.
    let file = dir.join("ares.log");
    let _ = std::fs::remove_file(&file);
    let mut command = common::process::ares();
    command.env_remove("RUST_LOG").args(["--port", "0", "--model", garbage.to_str().unwrap()]);
    let output = command.args(["--log-file", file.to_str().unwrap()]).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let short = self::stderr(&output);
    assert_eq!(short.matches("not a GGUF file").count(), 1, "{short}");
    assert!(short.lines().last().unwrap()[8..].starts_with("  ERROR: cannot open"), "{short}");
    let full = std::fs::read_to_string(&file).unwrap();
    assert!(full.contains("failed: cannot open") && full.contains("event=\"exit\""), "{full}");
}

#[test]
fn an_architecture_without_an_implementation_is_refused_by_name() {
    let path = toy_model("toy-model");
    let output = ares(&["--port", "0", "--model", path.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = stderr(&output);
    // The file is described first, which proves it was readable.
    let opened =
        stderr.lines().find(|l| l.contains("opened the model file")).expect("the model is logged");
    assert!(opened.contains(r#"architecture="toy""#), "{opened}");
    assert!(opened.contains("tensors=1") && opened.contains("toy.gguf"), "{opened}");
    assert!(
        stderr.contains("the model architecture 'toy' has no implementation on the devices"),
        "{stderr}"
    );
    assert!(stderr.contains("this build runs qwen35"), "{stderr}");
    assert!(!stderr.contains("listening"), "nothing is served: {stderr}");

    let nameless = scratch("nameless-model").join("nameless.gguf");
    GgufBuilder::new().tensor_f32("w", &[1], &[1.0]).write(&nameless).unwrap();
    let output = ares(&["--port", "0", "--model", nameless.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(self::stderr(&output).contains("declares no architecture"));
}

/// A file of the MTP block of another Mistral 5 model than the one that is loaded is refused by
/// what differs, before a device is touched.
#[test]
fn a_block_of_another_model_is_refused_by_name() {
    let dir = scratch("nemochonk-model");
    let (model, block) = (dir.join("tiny.gguf"), dir.join("block.gguf"));
    Synthetic::tiny(1).write(&model, Holds::Model).unwrap();
    let mut other = Synthetic::tiny(1);
    other.shape.n_vocab += 32;
    other.write(&block, Holds::Block).unwrap();
    let (model, block) = (model.to_str().unwrap(), block.to_str().unwrap());
    let output = ares(&["--port", "0", "--model", model, "--drafters", block]);
    assert_eq!(output.status.code(), Some(1));
    let refused = self::stderr(&output);
    let why = "the MTP block is of another model: its file describes the vocabulary differently";
    assert!(refused.contains("--drafters") && refused.contains(why), "{refused}");
    assert!(!refused.contains("listening"), "nothing is served: {refused}");
}

#[test]
fn a_port_in_use_is_reported_before_the_model_is_looked_at() {
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let path = toy_model("port-in-use");
    let output = ares(&["--port", &port, "--model", path.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = stderr(&output);
    assert!(stderr.contains("cannot listen on 127.0.0.1"), "{stderr}");
    assert!(!stderr.contains("opened the model file"), "{stderr}");
}

#[test]
fn the_defaults_of_requests_are_checked_before_anything_is_started() {
    let output = ares(&["--model", "m.gguf", "--top-p", "1.5"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(
        stderr(&output).contains("option '--top-p': '1.5' is not a number above 0 and at most 1"),
        "{}",
        stderr(&output)
    );
    let output = ares(&["--model", "m.gguf", "--max-tokens", "9", "--max-tokens-limit", "8"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("max-tokens = 9 is more than max-tokens-limit = 8"));

    // A preset file: the file, the line and the reason, and the name Ares
    // has for an option of llama-server.
    let dir = scratch("defaults-refused");
    let model = toy_model("defaults-refused-model");
    let preset = dir.join("models.ini");
    for (keys, line, reason) in [
        ("temperature = 1.0\ntop-p = 2\n", 4, "top-p = '2' is not a number above 0"),
        ("temp = 1.0\n", 3, "Ares has no option 'temp': the temperature of a request"),
        ("n-predict = 96000\n", 3, "Ares has no option 'n-predict': the limit of tokens"),
        ("max-tokens = 9\nmax-tokens-limit = 8\n", 4, "[toy]: max-tokens = 9 is more than"),
    ] {
        std::fs::write(&preset, format!("[toy]\nmodel = {}\n{keys}", model.display())).unwrap();
        let output = ares(&["--port", "0", "--models-preset", preset.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(2), "{keys}");
        let stderr = stderr(&output);
        let at = format!("{}:{line}: ", preset.display());
        assert!(stderr.contains(&at) && stderr.contains(reason), "{keys}: {stderr}");
        assert!(!stderr.contains("listening"), "{stderr}");
    }
}

/// A host model with the sampling keys `build` adds.
fn host_with_sampling(name: &str, build: impl FnOnce(GgufBuilder) -> GgufBuilder) -> PathBuf {
    let path = scratch(name).join("host.gguf");
    build(GgufBuilder::new().str("general.architecture", "ares-host"))
        .tensor_f32("w", &[1], &[0.0])
        .write(&path)
        .unwrap();
    path
}

#[test]
fn the_model_file_s_sampling_defaults_are_logged_reported_and_given_to_a_request() {
    let model = host_with_sampling("sampling-keys", |b| {
        b.f32("general.sampling.temp", 1.0)
            .u32("general.sampling.top_k", 20)
            .f32("general.sampling.top_p", 0.95)
            .f32("general.sampling.min_p", 0.005)
            .f32("general.sampling.not_a_known_key", 0.25)
            .u32("general.sampling.mirostat", 2)
    });
    let mut server = serve(&["--model", model.to_str().unwrap(), "--top-p", "0.8"]);
    let props = server.get("/props").json();
    assert_eq!(
        props["default_generation_settings"]["params"],
        json!({"temperature": 1.0, "top_k": 20, "top_p": 0.8, "min_p": 0.005}),
        "{props}"
    );
    let list = server.get("/v1/models").json();
    assert_eq!(
        list["data"][0]["defaults"],
        json!({"temperature": 1.0, "top_k": 20, "top_p": 0.8, "min_p": 0.005}),
        "{list}"
    );
    let log = server.logged().join("\n");
    assert!(
        log.contains(
            "the model file's sampling defaults: temperature=1.0 top_k=20 top_p=0.95 min_p=0.005"
        ),
        "{log}"
    );
    // A key Ares does not take is named once in the log.
    assert_eq!(log.matches("general.sampling.not_a_known_key").count(), 1, "{log}");
    assert_eq!(log.matches("general.sampling.mirostat").count(), 1, "{log}");
    let body = json!({
        "model": server.model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
    });
    let reply = server.post("/v1/chat/completions", &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let log = server.stop().join("\n");
    assert!(log.contains("temperature 1, top_k 20, top_p 0.8, min_p 0.005"), "{log}");
}

#[test]
fn a_bad_sampling_value_warns_and_the_load_goes_on_and_a_file_without_keys_says_so() {
    let model = host_with_sampling("sampling-bad", |b| {
        b.f32("general.sampling.temp", 1.0).f32("general.sampling.top_p", 1.5)
    });
    let mut server = serve(&["--model", model.to_str().unwrap()]);
    assert_eq!(server.get("/health").status, 200);
    let props = server.get("/props").json();
    assert_eq!(
        props["default_generation_settings"]["params"],
        json!({"temperature": 1.0}),
        "{props}"
    );
    let log = server.logged().join("\n");
    assert!(
        log.contains("general.sampling.top_p") && log.contains("1.5") && log.contains("not taken"),
        "{log}"
    );
    let body = json!({"model": server.model, "prompt": "hello", "max_tokens": 1});
    assert_eq!(server.post("/v1/completions", &body).status, 200);
    server.stop();

    let plain = host_with_sampling("sampling-none", |b| b);
    let mut server = serve(&["--model", plain.to_str().unwrap()]);
    let log = server.logged().join("\n");
    assert!(log.contains("the model file names no sampling defaults"), "{log}");
    let list = server.get("/v1/models").json();
    assert_eq!(list["data"][0]["defaults"], json!({}), "{list}");
    server.stop();
}

#[test]
fn the_start_log_says_a_model_whose_file_is_not_there_yet_is_read_when_it_loads() {
    let dir = scratch("sampling-unread");
    let ini = dir.join("models.ini");
    let text =
        format!("[m]\nmodel = qwen3.8-27b\nquant = UD-IQ1_S\nmodels-dir = {}\n", dir.display());
    std::fs::write(&ini, text).unwrap();
    let mut server = serve(&["--models-preset", ini.to_str().unwrap()]);
    let log = server.logged().join("\n");
    assert!(log.contains("the model file cannot be read yet"), "{log}");
    assert!(log.contains("its file is read when it loads"), "{log}");
    let list = server.get("/v1/models").json();
    assert_eq!(list["data"][0]["id"], "m");
    server.stop();
}

#[test]
fn a_drafter_s_and_a_projector_s_sampling_keys_are_not_read() {
    let main = host_with_sampling("sampling-main", |b| b);
    let keys = scratch("sampling-other-keys").join("keys.gguf");
    GgufBuilder::new()
        .str("general.architecture", "clip")
        .f32("general.sampling.temp", 1.0)
        .u32("general.sampling.top_k", 20)
        .f32("general.sampling.top_p", 0.95)
        .tensor_f32("w", &[1], &[0.0])
        .write(&keys)
        .unwrap();
    let mut server = serve(&[
        "--model",
        main.to_str().unwrap(),
        "--mmproj",
        keys.to_str().unwrap(),
        "--drafters",
        keys.to_str().unwrap(),
    ]);
    let list = server.get("/v1/models").json();
    assert_eq!(list["data"][0]["defaults"], json!({}), "{list}");
    let props = server.get("/props").json();
    assert_eq!(props["default_generation_settings"]["params"], json!({}), "{props}");
    let log = server.logged().join("\n");
    assert!(log.contains("the model file names no sampling defaults"), "{log}");
    assert!(!log.contains("general.sampling"), "{log}");
    server.stop();
}

/// A server of a preset file loads no model before a request names one, so
/// it starts without a device: its log and its model list are looked at, and
/// it is stopped.
#[test]
fn a_preset_file_is_served_with_its_defaults_in_the_log_and_in_the_model_list() {
    let dir = scratch("defaults-served");
    let model = toy_model("defaults-served-model");
    let preset = dir.join("models.ini");
    let text = format!(
        "[*]\ntemperature = 1.0\ntop-p = 0.95\ntop-k = 20\nmax-tokens = 96000\n\
         [toy]\nmodel = {0}\npresence-penalty = 0.0\n\
         [short]\nmodel = {0}\ntemperature = 0.7\nmax-tokens-limit = 512\n\
         [plain]\nmodel = {0}\n",
        model.display()
    );
    std::fs::write(&preset, text).unwrap();
    let mut server = serve(&["--models-preset", preset.to_str().unwrap(), "--max-tokens", "500"]);
    let list = server.get("/v1/models");
    let said = server.logged().join("\n");
    server.stop();

    // The first line names the binary.
    let first = said.lines().next().unwrap_or_default();
    assert!(first.ends_with(ares_server::BUILD_INFO), "{said}");

    // The command line's option holds over the file's for every model.
    for line in [
        "a field a request leaves out: temperature=1.0 top_k=20 top_p=0.95 presence_penalty=0.0 \
         max_tokens=500 model=\"toy\"",
        "a field a request leaves out: temperature=0.7 top_k=20 top_p=0.95 max_tokens=500; no \
         reply is longer than 512 tokens model=\"short\"",
    ] {
        assert!(said.contains(line), "{line}:\n{said}");
    }
    assert_eq!(said.matches("a field a request leaves out").count(), 3, "once a model:\n{said}");
    assert_eq!(list.status, 200, "{}", list.body);
    let expected = json!([
        {
            "id": "toy", "object": "model", "owned_by": "ares", "aliases": [],
            "status": {"value": "unloaded"},
            "defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95,
                         "presence_penalty": 0.0, "max_tokens": 500}
        },
        {
            "id": "short", "object": "model", "owned_by": "ares", "aliases": [],
            "status": {"value": "unloaded"},
            "defaults": {"temperature": 0.7, "top_k": 20, "top_p": 0.95, "max_tokens": 500},
            "max_tokens_limit": 512
        },
        {
            "id": "plain", "object": "model", "owned_by": "ares", "aliases": [],
            "status": {"value": "unloaded"},
            "defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "max_tokens": 500}
        }
    ]);
    assert_eq!(list.json()["data"], expected, "{}", list.body);
}

#[test]
fn a_preset_file_that_cannot_be_served_is_refused_with_its_line() {
    let dir = scratch("refused");
    let model = dir.join("m.gguf");
    std::fs::write(&model, b"not a model").unwrap();
    let ini = dir.join("models.ini");
    let run = |text: &str, flags: &[&str]| {
        std::fs::write(&ini, text.replace("MODEL", model.to_str().unwrap())).unwrap();
        let mut args = vec!["--port", "0", "--models-preset", ini.to_str().unwrap()];
        args.extend(flags);
        let output = ares(&args);
        (output.status.code(), stderr(&output))
    };
    let (code, said) = run("[m]\nmodel = MODEL\nctx-size = 4096\n", &[]);
    assert_eq!(code, Some(2), "{said}");
    let wanted =
        format!("error: {}:3: Ares has no option 'ctx-size': the context is", ini.display());
    assert!(said.starts_with(&wanted), "{said}");
    assert!(!said.contains("listening"), "nothing is served: {said}");

    let (code, said) = run("[m]\nmodel = /nowhere/m.gguf\n", &[]);
    assert_eq!(code, Some(2));
    assert!(
        said.contains("models.ini:2: the model file '/nowhere/m.gguf' does not exist"),
        "{said}"
    );
    // A model on the command line and a preset file exclude each other.
    let (code, said) = run("[m]\nmodel = MODEL\n", &["--model", "x.gguf"]);
    assert_eq!(code, Some(2));
    assert!(said.contains("--model and --models-preset are both given"), "{said}");
    let (code, said) = run("[m]\nmodel = MODEL\n", &["--context", "none"]);
    assert_eq!(code, Some(2));
    assert!(said.contains("option '--context': 'none' is not a number of tokens"), "{said}");
}

/// A model of a preset file that fails to load is listed with its reason and
/// leaves the server serving; nothing loaded, the server stops in order.
#[test]
fn a_preset_file_is_served_with_a_failed_load_listed_and_stops_in_order() {
    let dir = scratch("served");
    let model = dir.join("garbage.gguf");
    std::fs::write(&model, b"this is not a model file at all").unwrap();
    let ini = dir.join("models.ini");
    let text =
        format!("[*]\nidle-unload = 10m\n[broken]\nmodel = {}\naliases = b\n", model.display());
    std::fs::write(&ini, text).unwrap();
    // The server listens at once: nothing is loaded before a request.
    let server = serve(&["--models-preset", ini.to_str().unwrap()]);
    let list = server.get("/v1/models").body;
    assert!(list.contains(r#""status":{"value":"unloaded"}"#), "{list}");
    let answer = server.post("/v1/completions", &json!({"model": "b", "prompt": "hi"}));
    assert_eq!(answer.status, 503, "{}", answer.body);
    let error = &answer.body;
    assert!(error.contains("model_load_failed") && error.contains("not a GGUF file"), "{error}");
    let list = server.get("/v1/models").body;
    assert!(list.contains(r#""value":"failed""#) && list.contains("not a GGUF file"), "{list}");
    server.stop();
}

/// A model the binary serves without a GPU: the runtime's host executor over
/// its synthetic model, whose text means nothing (architecture `ares-host`).
fn host_model(dir: &str) -> PathBuf {
    let path = scratch(dir).join("host.gguf");
    GgufBuilder::new()
        .str("general.architecture", "ares-host")
        .tensor_f32("w", &[1], &[0.0])
        .write(&path)
        .unwrap();
    path
}

/// The log as people get it: a start of a few short lines that ends with the address, one line for
/// a request, no fields, no module paths and no ids; and the full log in the file beside it.
#[test]
fn the_terminal_has_the_short_log_and_the_file_the_full_one() {
    let file = scratch("short-log").join("ares.log");
    let _ = std::fs::remove_file(&file);
    let model = host_model("short-log-model");
    let mut command = common::process::ares();
    command.env_remove("RUST_LOG");
    command.args(["--port", "0", "--model", model.to_str().unwrap()]);
    command.args(["--log-file", file.to_str().unwrap()]);
    let mut server = Server::spawn(command, LIMIT);
    let ready = server.wait_for_log("listening on http://");
    let address = ready.split("http://").nth(1).unwrap().trim().to_owned();
    server.at(address);
    let body = json!({"model": "host", "prompt": "hello", "max_tokens": 4});
    assert_eq!(server.post("/v1/completions", &body).status, 200);
    server.wait_for_log("#1    done      read ");
    let short = server.stop();

    assert!(short[0].ends_with(ares_server::BUILD_INFO), "{short:#?}");
    assert!(ready[10..].starts_with("Ready     after "), "{ready}");
    let start = short.iter().position(|line| *line == ready).unwrap();
    assert!(start < 20, "{short:#?}");
    for line in &short {
        assert_eq!(line.as_bytes()[2], b':', "the local time: {line}");
        assert!(!line.contains("ares_server") && !line.contains(" INFO "), "{line}");
        assert!(!line.contains("event=") && !line.contains("request 1"), "{line}");
    }
    let done = short.iter().filter(|line| line.contains("#1 ")).count();
    assert_eq!(done, 1, "one line a request: {short:#?}");
    let full = std::fs::read_to_string(&file).unwrap();
    for line in ["ares_server::load: opened the model file", " prompt eval time = ", "listening"] {
        assert!(full.contains(line), "{line}: {full}");
    }
    assert!(!full.contains("Ready     after") && full.trim_end().ends_with("stopped"), "{full}");
}

#[test]
fn a_step_that_does_not_come_back_restarts_the_server_in_place_on_its_port() {
    let dir = scratch("restart");
    let hold = dir.join("hold");
    let _ = std::fs::remove_file(&hold);
    let model = host_model("restart-model");
    let mut command = common::process::ares();
    command
        .args(["--port", "0", "--model", model.to_str().unwrap(), "--watchdog", "2"])
        .env(ares_runtime::HOLD_STEPS_WHILE, &hold);
    let mut server = Server::start(command, LIMIT);
    let (pid, address) = (server.pid(), server.address.clone());
    let body = json!({"model": server.model, "prompt": "hello", "max_tokens": 4});
    assert_eq!(server.post("/v1/completions", &body).status, 200);

    // The steps are held: the watchdog finds one that does not come back
    // after 2 s. The request in flight is answered that the server restarts
    // in place, with the reason, and so is the one that waited behind it.
    std::fs::write(&hold, b"").unwrap();
    let client: &common::process::Client = &server;
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(|| client.post("/v1/completions", &body));
        std::thread::sleep(Duration::from_millis(300));
        let second = scope.spawn(|| client.post("/v1/completions", &body));
        (first.join().unwrap(), second.join().unwrap())
    });
    for reply in [&first, &second] {
        assert_eq!(reply.status, 503, "{}", reply.body);
        let error = &reply.json()["error"];
        assert_eq!(error["code"], "restarting", "{}", reply.body);
        let message = error["message"].as_str().unwrap();
        assert!(message.contains("stuck") && message.contains("watchdog"), "{message}");
    }
    server.wait_for_log("restarting in place");
    std::fs::remove_file(&hold).unwrap();

    // The same process serves on the same port again, the model loaded anew.
    let taken = server.wait_for_log("listening socket is taken over");
    assert!(taken.contains("restarted in place"), "{taken}");
    server.wait_for_log("listening");
    assert_eq!((server.pid(), server.address.clone()), (pid, address));
    assert!(server.exited().is_none(), "{:#?}", server.logged());
    assert_eq!(server.post("/v1/completions", &body).status, 200);
    let log = server.stop();
    assert!(log.iter().any(|line| line.contains("ERROR") && line.contains("stuck")), "{log:#?}");
}

#[test]
fn what_no_model_by_name_can_be_is_refused_before_anything_is_fetched() {
    let dir = scratch("names");
    let at = dir.to_str().unwrap();
    let refused = |args: &[&str]| {
        let output = ares(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {}", stderr(&output));
        stderr(&output)
    };
    let said = refused(&["--model", "qwen3.8-27b", "--quant", "UD-Q9", "--models-dir", at]);
    assert!(said.contains("qwen3.8-27b has no quant UD-Q9: there are UD-IQ1_S, "), "{said}");
    let said = refused(&["--model", "m.gguf", "--quant", "UD-Q4_K_XL"]);
    assert!(said.contains("the file is the quant"), "{said}");
    let said = refused(&["--quant", "UD-Q4_K_XL"]);
    assert!(said.contains("qwen3.8-27b, qwen3.8-flash-next"), "{said}");
    let said = refused(&["--hf-repo", "unsloth/x"]);
    assert!(said.contains("a model by name is 'model'"), "{said}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "nothing was written");

    // A path that is not there may have been meant as a name.
    let output = ares(&["--model", "./qwen3.8-27b", "--port", "0"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("the models by name are qwen3.8-27b, "), "{output:?}");
}

/// The one client of Hugging Face is made in `main`: nothing else of the server can fetch, and no
/// test can reach the network.
#[test]
fn the_network_is_reached_from_main_alone() {
    fn look(dir: &std::path::Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                look(&path, found);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                let call = concat!("Hub::hugging", "_face()");
                if text.contains(call) {
                    found
                        .push(path.to_str().unwrap().rsplit("/crates/").next().unwrap().to_owned());
                }
            }
        }
    }
    let mut found = Vec::new();
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    for krate in std::fs::read_dir(crates).unwrap().flatten() {
        for part in ["src", "tests", "examples"] {
            let dir = krate.path().join(part);
            if dir.is_dir() {
                look(&dir, &mut found);
            }
        }
    }
    found.sort();
    // The client's own file asks it for its address, which needs no network.
    assert_eq!(found, ["hub/src/client.rs", "server/src/main.rs"]);
}
