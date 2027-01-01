//! The `ares` server binary.
//!
//! `ares --model <file.gguf>` binds the port, loads the model onto the
//! devices (see `ares_server::load`), serves it, and on SIGINT or SIGTERM
//! stops in order: no new connections, running requests finish or are ended,
//! the engine's threads are joined, the devices released, and only then does
//! the process exit. `ares --models-preset <file.ini>` serves the models of a
//! preset file the same way, each loaded when a request names it (see
//! `ares_server::models`).

mod cli;
mod log_queue;
mod restart;

use std::io::IsTerminal;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use ares_runtime::LateWriters;
use ares_server::load::DeviceLoader;
use ares_server::models::{AcquireError, Models, SystemClock};
use ares_server::options;
use ares_server::preset::Presets;
use ares_server::{Config, progress, say, serve_models, tell};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

fn main() -> ExitCode {
    // The server's image started again to read one PDF or image of a request (`reader`):
    // nothing of the server runs in it.
    if let Some(budget) = std::env::var_os(ares_server::PDF_READER) {
        return ares_server::serve_pdf_reader(&budget.to_string_lossy());
    }
    if let Some(left) = std::env::var_os(ares_server::IMAGE_READER) {
        return ares_server::serve_image_reader(&left.to_string_lossy());
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build();
    match runtime {
        Ok(runtime) => runtime.block_on(serve()),
        Err(error) => {
            eprintln!("error: the async runtime cannot start: {error}");
            ExitCode::from(1)
        }
    }
}

async fn serve() -> ExitCode {
    // The PDFs and images of requests are read by this image started again (`/proc/self/exe`, the file
    // this process runs even when a newer binary took its name).
    ares_server::read_files_with(std::path::PathBuf::from("/proc/self/exe"));
    // Only the variables of Ares' own options are read (`ARES_CONTEXT`), never
    // a name without the prefix, but `HOME` for a `~` in `--self-check-models`.
    let environment = |name: &str| std::env::var_os(name);
    let options = match cli::parse_with(std::env::args_os().skip(1), &environment) {
        Ok(cli::Command::Run(options)) => *options,
        Ok(cli::Command::SelfCheck(check)) => return self_check(*check).await,
        Ok(cli::Command::Setup(setup)) => return run_setup(*setup).await,
        Ok(cli::Command::Help) => {
            print!("{}", cli::usage());
            return ExitCode::SUCCESS;
        }
        Ok(cli::Command::HelpJson) => {
            println!("{}", ares_server::options::help_json());
            return ExitCode::SUCCESS;
        }
        Ok(cli::Command::CheckPreset(options)) => return check_preset(*options),
        Ok(cli::Command::Version) => {
            println!("{}", ares_server::BUILD_INFO);
            return ExitCode::SUCCESS;
        }
        Ok(cli::Command::ListDevices) => {
            print!("{}", ares_server::load::list_devices());
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("error: {error}\nrun 'ares --help' for the options");
            return ExitCode::from(2);
        }
    };
    // One model on the command line is the one preset of a server without a
    // preset file. A file that cannot be served is refused here, with its
    // line, before anything is started.
    let cli::Options { host, port, timeout, log, access, presets, vram, model, given } = options;
    let (presets, single) = match &presets {
        Some(file) => match Presets::read(file, &given) {
            Ok(presets) => (presets, None),
            Err(error) => {
                eprintln!("error: {error}\nrun 'ares --help' for the options");
                return ExitCode::from(2);
            }
        },
        None => {
            let presets = Presets::single(model);
            let id = presets.models[0].id.clone();
            (presets, Some(id))
        }
    };

    // The VRAM cap is the server's, for the devices of every model: one that
    // cannot be is refused before anything is started.
    let loads: Vec<_> = presets.models.iter().map(|preset| preset.options.load.clone()).collect();
    if let Err(error) = ares_server::load::set_vram_cap(vram, &loads) {
        eprintln!("error: {error}\nrun 'ares --help' for the options");
        return ExitCode::from(2);
    }
    if let Err(error) = start_log(&log, true) {
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    // The first line of the log names the binary.
    tell!("{}", ares_server::BUILD_INFO);
    for place in options::take_ignored() {
        tracing::warn!(
            "{place}: the option 'keys' is ignored; the indexer's pooled keys are always f16"
        );
    }
    log_panics();
    if let Err(error) = test_switches() {
        tracing::error!(event = "exit", code = 2, reason = %error, "{error}");
        log_queue::flush();
        return ExitCode::from(2);
    }

    let code = match run(&host, port, timeout, log.text, &access, presets, single).await {
        Ok(()) => 0,
        Err(message) => {
            // The last line of a server that did not stop in order: the reason and the code, for
            // a program that supervises it (#310).
            tracing::error!(event = "exit", code = 1, reason = %message, "{message}");
            1
        }
    };
    // The engine has stopped in order, or never started; what waits of the
    // log is written. What may still run are threads
    // that outlive an engine: the watch of the machine's memory, which can
    // hold a model's tier of experts for a moment and free it there, and a
    // device thread that did not stop in time. The handlers for the end of
    // the process would tear the CUDA driver down under them (`exit_now`),
    // and the async runtime would wait for its blocking threads.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    log_queue::flush_after_a_stop();
    exit_now(code)
}

/// `ares --check-preset`: the problems of the preset file, a line each on standard error, and
/// the exit code 1; none: a line on standard output and 0 (`ares_server::check`).
fn check_preset(options: cli::Options) -> ExitCode {
    let Some(file) = &options.presets else { unreachable!("the command line names the file") };
    match ares_server::check::check_preset(file, &options.given) {
        Ok(models) => {
            let s = if models == 1 { "" } else { "s" };
            println!("{}: ok, {models} model{s}", file.display());
            ExitCode::SUCCESS
        }
        Err(problems) => {
            for problem in problems {
                eprintln!("{problem}");
            }
            ExitCode::from(1)
        }
    }
}

/// The switches for a tester, which are no options:
/// - `ARES_TEST_VULKAN_SUBGROUP=<n>` makes every pipeline of the Vulkan devices require subgroups
///   of `n` invocations where the device can run them (`ares_vulkan::require_subgroup_size`; the
///   tile kernels keep 32), so that a tester can compare the widths of a device whose range has
///   several (AMD's 32 and 64, #134). A device that cannot run it keeps its own width, and the
///   log says so when it is opened.
/// - `ARES_TEST_VULKAN_PLAIN=1` hides the cooperative matrices of the Vulkan devices
///   (`ares_vulkan::without_cooperative_matrices`), so that the prompt kernels of devices without
///   them (tiles in shared memory, #216) run on a card that has them, for a check of the whole
///   model against the matrix path on the same card.
/// - `ARES_TEST_VULKAN_CHECK_MATRICES=1` checks the cooperative matrices of every Vulkan device
///   against the host at load (`ares_vulkan::check_cooperative_matrices`), also on a driver and
///   an architecture the gate trusts, so that the check runs on the cards there are.
/// - `ARES_TEST_VULKAN_STEP=<levers>` records the Vulkan steps as main did before #134 in the
///   levers named (`barriers`, `batches`, `independent`, `all`; `ares_vulkan::turn_off_step_levers`),
///   so that a tester can time each lever against main's behaviour with one build.
fn test_switches() -> Result<(), String> {
    const SUBGROUP: &str = "ARES_TEST_VULKAN_SUBGROUP";
    const STEP: &str = "ARES_TEST_VULKAN_STEP";
    const PLAIN: &str = "ARES_TEST_VULKAN_PLAIN";
    const CHECK: &str = "ARES_TEST_VULKAN_CHECK_MATRICES";
    if let Some(text) = std::env::var_os(SUBGROUP) {
        let text = text.to_string_lossy();
        let lanes: u32 =
            text.trim().parse().map_err(|_| format!("{SUBGROUP}={text}: not a number"))?;
        ares_vulkan::require_subgroup_size(lanes).map_err(|e| format!("{SUBGROUP}={text}: {e}"))?;
        tracing::warn!(
            "{SUBGROUP}={lanes}: every pipeline of the Vulkan devices requires subgroups of \
             {lanes} invocations where the device can run them (a test switch, not for serving)"
        );
    }
    if std::env::var_os(PLAIN).is_some() {
        ares_vulkan::without_cooperative_matrices().map_err(|e| format!("{PLAIN}: {e}"))?;
        tracing::warn!(
            "{PLAIN}: the Vulkan devices' cooperative matrices are hidden, the prompt kernels run \
             on tiles in shared memory (a test switch, not for serving)"
        );
    }
    if std::env::var_os(CHECK).is_some() {
        ares_vulkan::check_cooperative_matrices().map_err(|e| format!("{CHECK}: {e}"))?;
        tracing::warn!(
            "{CHECK}: the Vulkan devices' cooperative matrices are checked against the host at \
             load, also where the driver is trusted (a test switch, not for serving)"
        );
    }
    if let Some(text) = std::env::var_os(STEP) {
        let text = text.to_string_lossy();
        ares_vulkan::turn_off_step_levers(&text).map_err(|e| format!("{STEP}={text}: {e}"))?;
        tracing::warn!(
            "{STEP}={text}: the Vulkan steps are recorded as before #134 in these levers (a test \
             switch, not for serving)"
        );
    }
    Ok(())
}

/// `ares --self-check`: checks the machine, writes the report and its
/// summary, and exits with 0 when nothing failed, 1 when something did.
async fn self_check(check: cli::SelfCheck) -> ExitCode {
    let cli::SelfCheck { check, vram, mut log } = check;
    let load = ares_server::plan::LoadOptions {
        devices: check.devices.clone(),
        ..ares_server::plan::LoadOptions::new("")
    };
    if let Err(error) = ares_server::load::set_vram_cap(vram, &[load]) {
        eprintln!("error: {error}\nrun 'ares --help' for the options");
        return ExitCode::from(2);
    }
    // The engine's log goes beside the report, for a report of a problem; the
    // terminal gets the check's own lines.
    if log.file.is_none() {
        log.file = Some(check.out.with_extension("log"));
    }
    if let Err(error) = start_log(&log, false) {
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    tracing::info!("{}", ares_server::BUILD_INFO);
    tracing::info!("self-check: {check:?}");
    log_panics();
    if let Err(error) = test_switches() {
        tracing::error!("{error}");
        log_queue::flush();
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    // A signal drops the check's future, and the guard of its synthetic model
    // removes the temporary directory on the way out.
    let mut signals = Signals::install();
    let code = tokio::select! {
        result = ares_server::selfcheck::run(&check) => match result {
            Ok(report) if report.result == "failed" => 1,
            Ok(_) => 0,
            Err(message) => {
                tracing::error!("self-check: {message}");
                eprintln!("error: {message}");
                1
            }
        },
        () = signals.next() => {
            tracing::info!("self-check: interrupted");
            1
        }
    };
    use std::io::Write;
    let _ = std::io::stdout().flush();
    log_queue::flush_after_a_stop();
    exit_now(code)
}

/// `ares setup`: asks for a model and a quant, fetches them, loads them once and writes a preset;
/// exits with 0 when it wrote one, 1 when it did not, 2 without a terminal.
async fn run_setup(setup: cli::Setup) -> ExitCode {
    // Before anything is looked at: a script that runs it gets the way to do without.
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        eprintln!("error: {}", ares_server::setup::NO_TERMINAL);
        return ExitCode::from(2);
    }
    let cli::Setup { setup: mut options, vram, mut log } = setup;
    let mut devices = ares_server::options::ModelOptions::default();
    for (flag, value) in &options.given {
        let _ = ares_server::options::set(&mut devices, flag, value);
    }
    if let Err(error) = ares_server::load::set_vram_cap(vram, std::slice::from_ref(&devices.load)) {
        eprintln!("error: {error}\nrun 'ares --help' for the options");
        return ExitCode::from(2);
    }
    // The terminal is the dialogue's; the engine's log goes to a file.
    let file = log.file.get_or_insert_with(|| std::path::PathBuf::from("ares-setup.log"));
    options.log = Some(std::path::absolute(&*file).unwrap_or_else(|_| file.clone()));
    if let Err(error) = start_log(&log, false) {
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    tracing::info!("{}", ares_server::BUILD_INFO);
    log_panics();

    // The one client there is, as the server's: what it fetches is what the model needs.
    let loader = DeviceLoader::fetching(ares_hub::Hub::hugging_face()).patient();
    let loader = Arc::new(loader);
    let mut steps =
        ares_server::setup::DeviceSteps::new(loader.clone(), tokio::runtime::Handle::current());
    // A signal ends a download or the load and keeps what came of it; at a question it ends setup.
    let busy = steps.busy();
    tokio::spawn(async move {
        let mut signals = Signals::install();
        signals.next().await;
        if busy.load(std::sync::atomic::Ordering::Acquire) {
            println!("\nstopping: what came is kept, and ares setup goes on from there");
            ares_server::models::Loader::stop(&*loader);
            signals.next().await;
        }
        println!();
        exit_now(130);
    });
    let ended = tokio::task::spawn_blocking(move || {
        ares_server::setup::run(&options, &mut ares_server::setup::Stdio, &mut steps)
    })
    .await;
    let code = match ended {
        Ok(Ok(_)) => 0,
        Ok(Err(_)) => 1,
        Err(error) => {
            tracing::error!("setup: {error}");
            1
        }
    };
    use std::io::Write;
    let _ = std::io::stdout().flush();
    log_queue::flush_after_a_stop();
    exit_now(code)
}

/// Writes a panic into the log, with its thread, its place and the stack, before
/// the default hook prints it and the release build aborts: a log file
/// (`--log-file`) or a journal then says why a core dump was made.
fn log_panics() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let place = info.location().map(|at| format!("{}:{}", at.file(), at.line()));
        tracing::error!(
            thread = thread.name().unwrap_or("unnamed"),
            place = place.as_deref().unwrap_or("unknown"),
            stack = %std::backtrace::Backtrace::force_capture(),
            "panicked: {}",
            info.payload_as_str().unwrap_or("without a message"),
        );
        log_queue::flush();
        default(info);
    }));
}

/// Where the log goes, and in which form ([`say`](mod@ares_server::say)). Standard error
/// (stdout is for output a user asks for, like --help) has the short form for
/// people. The full log goes to the file of `--log-file`, beside that where
/// `terminal` is set; without a file it takes the place of the short form when
/// it is asked for, as JSON or by a level (`RUST_LOG`). Colors only on a
/// terminal, so that a journal stays plain. A thread of its own writes each
/// ([`log_queue`]).
fn start_log(log: &cli::LogOptions, terminal: bool) -> Result<(), String> {
    use tracing_subscriber::Layer as _;
    let level = EnvFilter::try_from_default_env();
    let file = match &log.file {
        Some(path) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| format!("cannot open the log file '{}': {e}", path.display()))?,
        ),
        None => None,
    };
    let colors = std::io::stderr().is_terminal();
    let short = match file {
        Some(_) => terminal,
        None => !log.json && level.is_err(),
    };
    let queue = |queue: std::io::Result<log_queue::LogQueue>| {
        let queue = queue.map_err(|e| format!("cannot start the thread of the log: {e}"))?;
        Ok::<_, String>(queue.of_the_process())
    };
    let layer = tracing_subscriber::fmt::layer;
    let mut layers = Vec::new();
    if short {
        let to = queue(log_queue::LogQueue::start(std::io::stderr()))?;
        let short = layer().with_ansi(colors).event_format(say::Short).with_writer(to);
        layers.push(short.with_filter(filter_fn(say::for_people)).boxed());
    }
    if !short || file.is_some() {
        let (to, colors) = match file {
            Some(file) => (log_queue::LogQueue::start(file), false),
            None => (log_queue::LogQueue::start(std::io::stderr()), colors),
        };
        let to = queue(to)?;
        let full = match log.json {
            true => layer().json().with_writer(to).boxed(),
            false => layer().with_ansi(colors).with_writer(to).boxed(),
        };
        let level = level.unwrap_or_else(|_| EnvFilter::new("info"));
        layers.push(full.with_filter(level).with_filter(filter_fn(say::in_full)).boxed());
    }
    tracing_subscriber::registry().with(layers).init();
    Ok(())
}

async fn run(
    host: &str,
    port: u16,
    timeout: std::time::Duration,
    log_text: bool,
    access: &cli::AccessOptions,
    presets: Presets,
    single: Option<String>,
) -> Result<(), String> {
    let mut signals = Signals::install();

    // The port first: a port that is taken is known at once, before seconds
    // are spent on the weights. It answers from the start: until the one model
    // of `--model` is loaded with a 503 that says so. An image that restarted in place takes the socket of
    // the image before over.
    let listener = match restart::inherited() {
        Some(listener) => TcpListener::from_std(listener)
            .map_err(|e| format!("cannot serve the inherited listening socket: {e}"))?,
        None => TcpListener::bind((host, port))
            .await
            .map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?,
    };
    // A second descriptor of it, which a restart in place hands on.
    let kept = restart::keep(&listener)?;
    let address =
        listener.local_addr().map_err(|e| format!("cannot read the listen address: {e}"))?;
    let access = access.access(address.ip().is_loopback())?;
    if access.keys.is_empty() && !address.ip().is_loopback() {
        tracing::warn!(
            %address,
            "the server listens beyond this machine and wants no key: anyone who reaches the \
             port can use it (--api-key, --api-key-file)"
        );
    }
    let config =
        Config { access, timeout, log_text, tells_the_load: single.is_some(), ..Config::default() };
    progress::listens_at(&address, single.is_some());

    let offered = presets.models.len();
    // What a request to each model gets for the fields it leaves out, once.
    for preset in &presets.models {
        tracing::info!(model = preset.id.as_str(), "{}", preset.options.defaults);
    }
    // The one client there is: what it fetches is what a model by name needs.
    let loader = Arc::new(DeviceLoader::fetching(ares_hub::Hub::hugging_face()));
    let models = Arc::new(Models::start(presets, loader, Arc::new(SystemClock::default())));

    // How far the stop has come: 1, no new connections and running requests
    // finish; 2, they are ended. The signals step it up one at a time, and a
    // restart in place takes it to 2 at once: every request is answered that
    // the server restarts.
    let (stage, staged) = watch::channel(0u8);
    let at = |stage: u8| {
        let mut staged = staged.clone();
        async move {
            if staged.wait_for(|now| *now >= stage).await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    };
    let served = serve_models(listener, models.clone(), config, at(1), at(2));
    tokio::pin!(served);

    match &single {
        // One model on the command line is loaded at once, and a server that
        // cannot load it does not start. It says meanwhile that it loads.
        Some(id) => {
            let mut stop_after_load = false;
            let loading = models.wait_loaded(id);
            tokio::pin!(loading);
            loop {
                tokio::select! {
                    result = &mut loading => {
                        match result {
                            Ok(()) => break,
                            // A download that the signal ended: what came of it is kept.
                            Err(AcquireError::Failed { reason, .. }) if stop_after_load => {
                                tell!("stopped before the model was loaded: {reason}");
                                models.shutdown().await;
                                return Ok(());
                            }
                            Err(AcquireError::Failed { reason, .. }) => return Err(reason),
                            // A first step that did not come back: a new image
                            // would load again what may stick again, so the
                            // supervisor decides.
                            Err(AcquireError::Restarting { reason }) => {
                                tracing::error!(
                                    "{reason}: before the server served anything; exiting with \
                                     {} for the supervisor to start it again",
                                    restart::EXIT_RESTART
                                );
                                exit_now(restart::EXIT_RESTART);
                            }
                            Err(other) => return Err(format!("loading the model failed: {other:?}")),
                        }
                    }
                    () = signals.next() => {
                        if stop_after_load {
                            tracing::warn!("second signal: exiting without cleaning up");
                            exit_now(1);
                        }
                        tracing::warn!(
                            "stopping: a download ends now and keeps what it has; the upload of \
                             the weights cannot be interrupted, what fills the caches after it is \
                             cut short. A second signal exits at once"
                        );
                        models.stop_loads();
                        stop_after_load = true;
                    }
                    failed = &mut served => {
                        models.stop_loads();
                        models.shutdown().await;
                        return failed.map_err(|e| format!("the server failed: {e}"));
                    }
                }
            }
            if stop_after_load {
                let mut given = signals.counted(1, 2, |_| (), || exit_now(1));
                models.shutdown().await;
                wait_for_late_writers(&mut given).await;
                return Ok(());
            }
            tracing::info!(%address, model = id.as_str(), "listening");
        }
        // The models of a preset file are loaded when a request names them,
        // or from now on in the background if their sections say so.
        None => tracing::info!(%address, models = offered, "listening"),
    }

    let raise = move |to: u8| stage.send_modify(|now| *now = (*now).max(to));
    let raised = raise.clone();
    let mut given = signals.counted(0, 3, raised, || exit_now(1));
    let asked = models.clone();
    tokio::spawn(async move {
        asked.restart_asked().await;
        raise(2);
    });
    // The log says when the process's resident memory passes --ram, and of which kind (#343):
    // against the server's whole limit, not the room the models without a part share of it.
    tokio::spawn(ares_server::resident::watch(models.ram()));
    let served = served.await;
    if let Some(reason) = models.restarting() {
        // The other models are unloaded in order (their prompt caches are
        // written) while the driver answers, for a while at most; the stuck
        // one is left to the new image.
        // What their late writers have not written then ends with this image.
        let unloads = async {
            models.shutdown().await;
            finish_late_writers().await;
        };
        if tokio::time::timeout(RESTART_UNLOADS, unloads).await.is_err() {
            tracing::warn!("the other models did not unload in time: restarting without them");
            LateWriters::cut();
            finish_late_writers().await;
        }
        let _ = std::io::Write::flush(&mut std::io::stdout());
        restart::restart_in_place(kept, &reason);
    }
    // Every model is unloaded and the devices are released, whatever became
    // of the HTTP side.
    models.shutdown().await;
    wait_for_late_writers(&mut given).await;
    served.map_err(|e| format!("the server failed: {e}"))?;
    tell!("stopped");
    Ok(())
}

/// Waits for what the prompt caches of the unloaded models still write: at most the rest of the
/// two minutes a stop gives the drive, and its last sync. One more signal during the wait cuts it,
/// whatever signals came before, and the next exits at once.
async fn wait_for_late_writers(given: &mut Given) {
    if !LateWriters::busy() {
        return;
    }
    let begun = std::time::Instant::now();
    tell!(
        "the prompt cache is still being written, for two minutes at most: one more signal cuts it"
    );
    tokio::select! {
        () = finish_late_writers() => {}
        () = given.one_more() => {
            tracing::warn!("the prompt cache is cut: what is not written is computed again");
            LateWriters::cut();
            finish_late_writers().await;
        }
    }
    tracing::info!("waited {:.1} s for the prompt cache", begun.elapsed().as_secs_f64());
}

async fn finish_late_writers() {
    if let Ok(false) = tokio::task::spawn_blocking(LateWriters::finish).await {
        tracing::warn!("the prompt cache's drive hangs: going on without it");
    }
}

/// How long a restart in place waits for the models that are not stuck to
/// unload in order.
const RESTART_UNLOADS: std::time::Duration = std::time::Duration::from_secs(60);

/// Ends the process at once: as a signal asked, while the engine's threads may
/// still be inside the CUDA driver (a load uploads its weights, a step runs),
/// and after an orderly stop, beside threads that outlived the engine.
/// `std::process::exit` would run the driver's handlers for the end of the
/// process (`atexit`), which tear its state down under those threads, and the
/// driver may abort then: a SIGABRT and a core dump of all the RAM the process
/// holds.
/// `_exit` hands the process to the kernel, which frees everything. The lines of
/// the log that still wait are written first.
fn exit_now(code: i32) -> ! {
    log_queue::flush();
    // SAFETY: `_exit` ends the process without running anything of it; no
    // state of this program is touched.
    unsafe { libc::_exit(code) }
}

/// SIGINT and SIGTERM, one after the other: the first asks for an orderly
/// stop, the second for a stop that does not wait for running requests, and
/// the third ends the process ([`Signals::counted`]).
struct Signals {
    streams: Option<(tokio::signal::unix::Signal, tokio::signal::unix::Signal)>,
}

impl Signals {
    fn install() -> Self {
        use tokio::signal::unix::{SignalKind, signal};
        // Failing to install a handler leaves the process killable only by
        // the default action; serve rather than refuse to start.
        let streams = match (signal(SignalKind::terminate()), signal(SignalKind::interrupt())) {
            (Ok(terminate), Ok(interrupt)) => Some((terminate, interrupt)),
            _ => {
                tracing::warn!("cannot install signal handlers: an orderly stop is unavailable");
                None
            }
        };
        Self { streams }
    }

    /// Completes when the next signal arrives.
    async fn next(&mut self) {
        let Some((terminate, interrupt)) = &mut self.streams else {
            return std::future::pending().await;
        };
        tokio::select! {
            _ = terminate.recv() => tell!("SIGTERM received"),
            _ = interrupt.recv() => tell!("SIGINT received"),
        }
    }

    /// From now on a task takes the signals, whatever the server waits for. After the `given` so
    /// far each says to `raise` how many they are, and the one that makes them `last` ends the
    /// process (`exit`).
    fn counted(
        mut self,
        given: u32,
        last: u32,
        raise: impl Fn(u8) + Send + 'static,
        exit: impl FnOnce() + Send + 'static,
    ) -> Given {
        let (count, counted) = watch::channel(given);
        let last = Arc::new(AtomicU32::new(last));
        let ends_at = last.clone();
        tokio::spawn(async move {
            loop {
                self.next().await;
                let given = *count.borrow() + 1;
                if given >= ends_at.load(Ordering::SeqCst) {
                    tracing::warn!("signal {given}: exiting without cleaning up");
                    return exit();
                }
                raise(u8::try_from(given).unwrap_or(u8::MAX));
                count.send_replace(given);
            }
        });
        Given { counted, last }
    }
}

/// The signals given so far, which a task counts ([`Signals::counted`]).
struct Given {
    counted: watch::Receiver<u32>,
    last: Arc<AtomicU32>,
}

impl Given {
    /// Completes with the next signal after this call; the one after that ends the process.
    async fn one_more(&mut self) {
        let before = *self.counted.borrow_and_update();
        self.last.store(before + 2, Ordering::SeqCst);
        if self.counted.wait_for(|given| *given > before).await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    use tokio::sync::Mutex;

    use ares_api::{Engine, Event, EventSink, GenerateRequest, Prompt, RequestId, Sampling};
    use ares_runtime::testing::HostExecutor;
    use ares_runtime::{
        Runtime, RuntimeConfig, Split, SsdConfig, SsdGate, SyntheticConfig, SyntheticModel,
    };

    use super::*;

    /// Signals are the whole process's: one test at a time gives them.
    static SIGNALS: Mutex<()> = Mutex::const_new(());

    /// A third signal counts as `exited` and does not end the tests.
    fn counted(exited: &Arc<AtomicBool>) -> Given {
        let exited = exited.clone();
        Signals::install().counted(0, 3, |_| (), move || exited.store(true, Ordering::SeqCst))
    }

    /// Gives the process `signal`, the next after `before` of them.
    async fn give(given: &Given, signal: i32, before: u32) {
        // SAFETY: a handler of this signal is installed (`Signals::install`).
        unsafe { libc::raise(signal) };
        let mut counted = given.counted.clone();
        let arrives = counted.wait_for(|given| *given > before);
        tokio::time::timeout(Duration::from_secs(20), arrives).await.unwrap().unwrap();
    }

    /// An engine with something to write ends, and its drive takes as many records as `open` says.
    fn an_engine_whose_drive_stands_still(dir: &std::path::Path, open: &Arc<AtomicU32>) {
        let (open, armed) = (open.clone(), Arc::new(AtomicBool::new(false)));
        let stands = armed.clone();
        let gate = move || {
            let takes =
                || open.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
            while stands.load(Ordering::SeqCst) && takes().is_err() {
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let mut spec = SyntheticConfig::small(Split::Single, 1);
        spec.context_length = 2048;
        spec.prefix_cache = Some(4096);
        spec.durable = Some(1);
        let model = Arc::new(SyntheticModel::new(spec).unwrap());
        let config = RuntimeConfig {
            pages: 256,
            cells_per_page: 16,
            max_slots: 8,
            window_rows: 1,
            warm_up: false,
            cache_ram: 24 * 4096,
            ssd: Some(SsdConfig {
                min_cells: 48,
                before_write: Some(SsdGate(Arc::new(gate))),
                ..SsdConfig::new(dir, 1 << 30)
            }),
            ..RuntimeConfig::default()
        };
        let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
            .with_pool(config.pages, config.cells_per_page);
        let engine = Runtime::start(model, Box::new(host), config).unwrap();
        let (done, ended) = std::sync::mpsc::channel();
        let sink = EventSink::new(move |event| {
            if matches!(event, Event::Done { .. } | Event::Error(_)) {
                let _ = done.send(());
            }
            true
        });
        let request = GenerateRequest {
            lora: None,
            model: "synthetic".to_owned(),
            prompt: Prompt::Text("a".repeat(200)),
            sampling: Sampling::default(),
            max_tokens: Some(20),
            stop: Vec::new(),
            draft: true,
            cache: true,
            structure: None,
            priority: 0,
            id: RequestId(1),
        };
        engine.submit(request, sink).unwrap();
        ended.recv_timeout(Duration::from_secs(60)).unwrap();
        armed.store(true, Ordering::SeqCst);
        engine.shutdown();
        assert!(LateWriters::busy(), "the drive has everything already");
    }

    /// The signals count while the models are unloaded, which nothing of the server polls: the
    /// third ends the process at once.
    #[tokio::test]
    async fn the_third_signal_ends_the_process_while_the_models_are_unloaded() {
        let _one = SIGNALS.lock().await;
        let exited = Arc::new(AtomicBool::new(false));
        let given = counted(&exited);
        give(&given, libc::SIGTERM, 0).await;
        give(&given, libc::SIGINT, 1).await;
        // SAFETY: as in `give`.
        unsafe { libc::raise(libc::SIGTERM) };
        let begun = Instant::now();
        while !exited.load(Ordering::SeqCst) {
            assert!(begun.elapsed() < Duration::from_secs(20), "the third signal was not taken");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// The signals that led to the stop do not cut the prompt cache; the next one does.
    #[tokio::test]
    async fn only_a_signal_during_the_wait_cuts_the_late_writers() {
        let _one = SIGNALS.lock().await;
        let dir = std::env::temp_dir().join(format!("ares-late-signals-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (open, exited) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicBool::new(false)));
        let mut given = counted(&exited);
        give(&given, libc::SIGTERM, 0).await;
        give(&given, libc::SIGINT, 1).await;
        let at = (dir.clone(), open.clone());
        let ends = move || an_engine_whose_drive_stands_still(&at.0, &at.1);
        tokio::task::spawn_blocking(ends).await.unwrap();
        let counted = Given { counted: given.counted.clone(), last: given.last.clone() };
        {
            let wait = wait_for_late_writers(&mut given);
            tokio::pin!(wait);
            let early = tokio::time::timeout(Duration::from_millis(300), &mut wait).await;
            assert!(early.is_err(), "the signals before the wait cut it");
            give(&counted, libc::SIGTERM, 2).await;
            let early = tokio::time::timeout(Duration::from_millis(300), &mut wait).await;
            assert!(early.is_err(), "the record under way was not waited for");
            // The drive takes that one and no other.
            open.store(1, Ordering::SeqCst);
            tokio::time::timeout(Duration::from_secs(20), &mut wait).await.unwrap();
        }
        assert!(!exited.load(Ordering::SeqCst), "the signal that cuts the wait ended the process");
        assert!(!LateWriters::busy());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
