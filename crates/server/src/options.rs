//! The options: [`OPTIONS`], one table of every option of the server and of a
//! model with its names, where it may stand and its help, and the options of
//! one model, [`ModelOptions`]. What `ares --model` takes on its command line
//! (and in the environment and a configuration file) for the model it
//! serves, and what a section of a preset file holds under the same names,
//! go through [`lookup`] and [`set`], so there is one vocabulary and one
//! check of every value.

use std::path::PathBuf;

use ares_api::Json;

use crate::ReasoningFormat;
use crate::defaults::{self, Conflict, Defaults, Setting, field};
use crate::plan::{self, Backend, Drafter, ExpertPrune, LoadOptions, SplitKind};

/// What is set for one model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelOptions {
    pub load: LoadOptions,
    /// How the reasoning of a reply is returned when a request does not say.
    pub reasoning_format: ReasoningFormat,
    /// What a request gets for the fields it leaves out, and the most tokens
    /// of a reply.
    pub defaults: Defaults,
}

impl Default for ModelOptions {
    /// The built-in defaults: everything left to the devices and the model,
    /// and the thinking of earlier turns stays in the prompt.
    fn default() -> Self {
        let mut load = LoadOptions::new("");
        set_chat_variable(&mut load, "preserve_reasoning", Json::Bool(true));
        Self { load, reasoning_format: ReasoningFormat::default(), defaults: Defaults::default() }
    }
}

impl ModelOptions {
    /// Whether the options hold together, each being a value its option
    /// takes: [`set`] checks one value, this the combinations.
    pub fn check(&self) -> Result<(), Conflict> {
        crate::names::check(&self.load)?;
        self.defaults.check()
    }
}

/// Who an option is for, which says where it may stand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The command line alone: `--config` names where the others come from
    /// (or `ARES_CONFIG`), `--help` prints them, `--version` what the binary
    /// is.
    Command,
    /// The server, which no model has: the command line, its variable of the
    /// environment and the configuration file, not a section of a preset file.
    Server,
    /// A model: every place, a section of a preset file among them.
    Model,
}

/// How an option is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `--name value`; in a preset file `name = value`.
    Value,
    /// A switch without a value on the command line, which this spelling
    /// turns on (`true`) or off (`false`); in a preset file the name that
    /// turns it on, with `true` or `false`. [`set`] takes that word.
    Switch(bool),
}

/// A value an option does not take.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invalid {
    pub flag: &'static str,
    pub value: String,
    pub expected: &'static str,
}

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "option '{}': '{}' is not {}", self.flag, self.value, self.expected)
    }
}

/// One option: its names, where it may stand, how it is written, and its
/// lines in `ares --help`. Its key in a configuration or preset file is the
/// name without the dashes (`context`), its variable of the environment
/// `ARES_` and that key in capitals with underscores (`ARES_CONTEXT`).
#[derive(Debug, Clone, Copy)]
pub struct Opt {
    /// The one name (`--context`), under which a setter takes it.
    pub flag: &'static str,
    /// A shorter spelling of the command line, as llama-server has it (`-rea`).
    pub short: Option<&'static str>,
    /// What the value is, in the help (`<TOKENS>`); `None` for a switch.
    pub value: Option<&'static str>,
    /// The spelling of the command line that switches a switch off.
    pub off: Option<&'static str>,
    pub scope: Scope,
    /// Whether it may be given several times, each adding to the others.
    pub repeats: bool,
    /// The heading of the group of options it opens in the help.
    pub heading: Option<&'static str>,
    /// What it does, and its default, as the help says it: a paragraph, or
    /// lines apart where it has `\n`.
    pub help: &'static str,
    /// The words the value is one of, where they are fixed and the placeholder does not list
    /// them (`<a|b>` does): for `ares --help-json`.
    pub choices: &'static [&'static str],
    /// For a default of a field of a request: how the field is read, shown
    /// and filled.
    pub(crate) setting: Option<Setting>,
}

impl Opt {
    const fn new(
        scope: Scope,
        flag: &'static str,
        value: &'static str,
        help: &'static str,
    ) -> Self {
        Self {
            flag,
            short: None,
            value: Some(value),
            off: None,
            scope,
            repeats: false,
            heading: None,
            help,
            choices: &[],
            setting: None,
        }
    }

    const fn command(flag: &'static str, value: &'static str, help: &'static str) -> Self {
        Self::new(Scope::Command, flag, value, help)
    }

    const fn server(flag: &'static str, value: &'static str, help: &'static str) -> Self {
        Self::new(Scope::Server, flag, value, help)
    }

    const fn model(flag: &'static str, value: &'static str, help: &'static str) -> Self {
        Self::new(Scope::Model, flag, value, help)
    }

    /// The default of the field of a request that `setting` sets.
    pub(crate) const fn field(
        flag: &'static str,
        value: &'static str,
        help: &'static str,
        setting: Setting,
    ) -> Self {
        let mut opt = Self::model(flag, value, help);
        opt.setting = Some(setting);
        opt
    }

    /// The option is a switch; `off` is the spelling that switches it off,
    /// if it has one.
    const fn switch(mut self, off: Option<&'static str>) -> Self {
        self.value = None;
        self.off = off;
        self
    }

    const fn choices(mut self, choices: &'static [&'static str]) -> Self {
        self.choices = choices;
        self
    }

    const fn short(mut self, short: &'static str) -> Self {
        self.short = Some(short);
        self
    }

    const fn repeats(mut self) -> Self {
        self.repeats = true;
        self
    }

    const fn heading(mut self, heading: &'static str) -> Self {
        self.heading = Some(heading);
        self
    }

    /// The key of the option in a file.
    pub fn key(&self) -> &'static str {
        self.flag.trim_start_matches('-')
    }

    /// The value a key of a file gives the option's setter: a switch takes
    /// `true` or `false`.
    pub fn value_of_key(&self, value: &str) -> Result<String, String> {
        match (self.value, value) {
            (Some(_), _) | (None, "true" | "false") => Ok(value.to_owned()),
            (None, other) => Err(format!("{} = '{other}': write true or false", self.key())),
        }
    }
}

impl Opt {
    /// The words the value is one of: the listed `choices`, or the words of a placeholder
    /// written `<a|b>`. Empty for a value that is not one of a few words.
    pub fn choice_words(&self) -> Vec<&'static str> {
        if !self.choices.is_empty() {
            return self.choices.to_vec();
        }
        match self.value {
            Some(value) if value.contains('|') => {
                value.trim_matches(['<', '>']).split('|').collect()
            }
            _ => Vec::new(),
        }
    }

    /// What kind of value the option takes, as `ares --help-json` says it: `switch`, `number`,
    /// `size`, `list` (words separated by commas), `choice`, `path` or `text`.
    pub fn value_kind(&self) -> &'static str {
        let Some(value) = self.value else { return "switch" };
        if !self.choice_words().is_empty() {
            return "choice";
        }
        if let Some(setting) = &self.setting {
            return match setting.kind {
                "number" | "count" | "seed" | "version" => "number",
                "strings" | "order" => "list",
                "text" => "text",
                _ => "text",
            };
        }
        match value {
            "<N>" | "<ROWS>" | "<SECONDS>" | "<PORT>" | "<TOKENS>" | "<TOKENS/S>" | "<STEPS>"
            | "<SHARE>" => "number",
            "<SIZE>" => "size",
            "<LIST>" | "<KEYS>" => "list",
            "<FILE>" | "<DIR>" => "path",
            "<PATH or NAME>" | "<NAME>" | "<TEXT>" | "<ADDR>" | "<LEVEL>" | "<FORMAT>"
            | "<NAME=VALUE>" | "<JSON>" | "<RULE:RANK>" | "<KIND>" => "text",
            // A placeholder this table does not know is text: a new option never breaks the data.
            _ => "text",
        }
    }

    /// The default the help states (`[default: 4]`), as written there, which may be a
    /// sentence; `None` when the help states none.
    pub fn stated_default(&self) -> Option<&'static str> {
        let start = self.help.find("[default:")? + "[default:".len();
        let mut depth = 1usize;
        for (at, c) in self.help[start..].char_indices() {
            match c {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(self.help[start..start + at].trim());
                    }
                }
                _ => {}
            }
        }
        None
    }
}

/// Every option as data, for `ares --help-json`: what a program that supervises Ares reads
/// instead of the help text. One JSON object: `ares` (what the build is, as `--version` says
/// it), `architectures` (the `general.architecture` names of the models this build loads as a
/// main model, in the loader's stable order; drafter files are not among them) and `options`, in
/// the order of the help, each with
/// - `flag` (`--context`), `short` (`-rea`) and `off` (the spelling of a switch that switches
///   it off) where it has them, else null;
/// - `key`, the name in a configuration or preset file (`context`), and `env`, its variable of
///   the environment (`ARES_CONTEXT`), null for an option of the command line alone;
/// - `kind`: `switch`, `number`, `size`, `list`, `choice`, `path` or `text`; `value`, how the
///   help names its value (`<TOKENS>`), null for a switch;
/// - `choices`: the words of a `choice`, else an empty list;
/// - `default`: what the help states as the default, as it says it (often a sentence), null
///   where it states none;
/// - `scope`: `command` (the command line alone), `server` (the command line, the
///   environment and the configuration file) or `model` (also a section of a preset file;
///   on the command line it holds for every model);
/// - `repeats`: whether it may be given several times;
/// - `group`: the heading of the group it opens in the help, null for the others;
/// - `help`: the help text.
///
/// Beside `options` stands `preset_keys`: the three keys that exist only in a preset file
/// (`aliases`, `load-on-startup`, `idle-unload`), each with `key`, `kind`, `default` (null where
/// none, else the value) and `help`; the other keys of a section are the options of scope `model`.
pub fn help_json() -> String {
    let text = |value: Option<&str>| value.map_or(Json::Null, Json::from);
    let options: Vec<Json> = OPTIONS
        .iter()
        .map(|opt| {
            let (key, env) = match opt.scope {
                Scope::Command => (None, None),
                _ => (Some(opt.key().to_owned()), Some(variable_of(opt.flag))),
            };
            Json::object([
                ("flag", Json::from(opt.flag)),
                ("short", text(opt.short)),
                ("off", text(opt.off)),
                ("key", key.map_or(Json::Null, Json::from)),
                ("env", env.map_or(Json::Null, Json::from)),
                ("kind", Json::from(opt.value_kind())),
                ("value", text(opt.value.filter(|value| !value.is_empty()))),
                ("choices", Json::from(opt.choice_words())),
                ("default", text(opt.stated_default())),
                (
                    "scope",
                    Json::from(match opt.scope {
                        Scope::Command => "command",
                        Scope::Server => "server",
                        Scope::Model => "model",
                    }),
                ),
                ("repeats", Json::from(opt.repeats)),
                ("group", text(opt.heading)),
                ("help", Json::from(opt.help)),
            ])
        })
        .collect();
    let preset_keys: Vec<Json> = PRESET_KEYS
        .iter()
        .map(|&(key, kind, default, help)| {
            Json::object([
                ("key", Json::from(key)),
                ("kind", Json::from(kind)),
                ("default", text(default)),
                ("help", Json::from(help)),
            ])
        })
        .collect();
    let architectures: Vec<Json> = crate::load::architectures().map(Json::from).collect();
    let document = Json::object([
        ("ares", Json::from(crate::BUILD_INFO)),
        ("architectures", Json::Array(architectures)),
        ("options", Json::Array(options)),
        ("preset_keys", Json::Array(preset_keys)),
    ]);
    serde_json::to_string_pretty(&document).expect("JSON serializes")
}

/// The keys only a preset file has, as `ares --help-json` lists them: key, kind, default, help.
const PRESET_KEYS: &[(&str, &str, Option<&str>, &str)] = &[
    (
        "aliases",
        "list",
        None,
        "More ids the model answers to, separated by commas; only in a model's section",
    ),
    (
        "load-on-startup",
        "switch",
        Some("false"),
        "true: the model is loaded when the server starts, not at its first request",
    ),
    (
        "idle-unload",
        "text",
        Some("never"),
        "How long the model stays loaded without a request: seconds, a number with s, m or h, or never",
    ),
];

/// The variable of the environment that is an option's: `ARES_` and its name in capitals with
/// underscores.
pub fn variable_of(flag: &str) -> String {
    format!("ARES_{}", flag.trim_start_matches('-').replace('-', "_").to_ascii_uppercase())
}

/// Every option, in the order of the help.
pub const OPTIONS: &[Opt] = &[
    Opt::command(
        "--config",
        "<FILE>",
        "A file of options, one on each line: name = value; lines that begin with # or ; are \
         comments [default: ARES_CONFIG, else none]",
    ),
    Opt::command("--help", "", "Print this help").short("-h").switch(None),
    Opt::command(
        "--version",
        "",
        "Print what the build is: ares v<version> (<commit>, <date>) for a release, ares \
         <commit> (<date>) for any other build",
    )
    .short("-V")
    .switch(None),
    Opt::command(
        "--list-devices",
        "",
        "Print the devices of this machine and exit: the name --devices takes (CUDA0, \
         ROCm0, Vulkan0), the backend, the GPU, its memory, whether it is its own or the system's \
         (unified) and the displays it drives",
    )
    .switch(None),
    Opt::command(
        "--help-json",
        "",
        "Print every option as JSON and exit: its flag, its key in a file, its variable of the \
         environment, the kind of its value, its choices, its default, its scope and its help, \
         and the model architectures the build loads",
    )
    .switch(None),
    Opt::command(
        "--check-preset",
        "<FILE>",
        "Check a preset file and exit, loading nothing and touching no device, so it can run \
         while another Ares serves: the file's keys and values, the options of each model against \
         each other and against its file's metadata (the file opens, its architecture and keys \
         are known, its drafters, projector, vocabulary and chat template are there). Exits 0 \
         when Ares would start on it, else 1 with a line for every problem. Takes the options a \
         start would get on the command line; a model by name that is not downloaded yet is \
         fetched by the load and not checked here, and the numbers of --devices are not checked",
    ),
    Opt::model(
        "--model",
        "<PATH or NAME>",
        "The model to load and serve: a GGUF file (any part of a split model), or a model by \
         name, qwen3.8-27b, qwen3.8-flash-next, qwen4-35b-a3b, muse-glimmer or mistral-5-nano, \
         which is fetched from Hugging Face (unsloth's files at the revision this version of Ares \
         names, sha256 checked) if it is not in the models directory yet. Nothing else is fetched, \
         and nothing is sent",
    ),
    Opt::model(
        "--quant",
        "<NAME>",
        "The quant of a model by name, any that unsloth has of it (UD-Q4_K_XL) [default: the \
         one Ares recommends for this machine, chosen once and kept in the models directory]",
    ),
    Opt::model(
        "--models-dir",
        "<DIR>",
        "Where models by name are kept [default: $XDG_DATA_HOME/ares/models, else \
         ~/.local/share/ares/models]",
    ),
    Opt::server(
        "--models-preset",
        "<FILE>",
        "Serve several models from a preset file: an INI file with one section for each \
         model, named by the id requests use, and a section [*] for all of them. A section \
         holds the options of a model below under their names (context = 32768), and aliases, \
         load-on-startup and idle-unload. A model is loaded when a request names it and \
         unloaded when another needs its room or when it was idle for its idle-unload. An \
         option given here on the command line holds for every model",
    ),
    Opt::server("--host", "<ADDR>", "Address to listen on [default: 127.0.0.1]"),
    Opt::server("--port", "<PORT>", "Port to listen on, 0 picks a free one [default: 8000]"),
    Opt::server(
        "--timeout",
        "<SECONDS>",
        "How long a client may take to send a request, and to take what one write of an \
         answer sent; then the connection is closed and its request ended. A reply the \
         engine takes long for is never cut [default: 600]",
    ),
    Opt::server(
        "--api-key",
        "<KEYS>",
        "Keys a request must carry one of, separated by commas, as 'Authorization: Bearer \
         <key>' or 'x-api-key: <key>'; /health stays open [default: none, no key is asked for]",
    )
    .heading("Who may use the server."),
    Opt::server(
        "--api-key-file",
        "<FILE>",
        "A file of more keys, one on each line; lines that begin with # are comments",
    ),
    Opt::server(
        "--allowed-hosts",
        "<LIST>",
        "Names in a request's Host that the server answers to besides its local ones \
         (localhost, addresses), separated by commas, or * for any. A server on a loopback \
         address without keys answers only to its local names, against web pages that \
         rebind a name of theirs to it; with these names the check holds for every address \
         and with keys too, and with keys the page a request comes from is checked as well \
         [default: the local names on a loopback address without keys, else any]",
    ),
    Opt::server(
        "--cors-origins",
        "<LIST>",
        "Origins whose web pages may call the server from a browser and read its answers \
         (CORS), such as https://chat.example.org, separated by commas, or * for any. Without \
         keys (or with keys and allowed hosts) a request from a page of any other site is \
         refused, unless the page is of this machine (localhost, a loopback address), of the \
         server's own name or of an allowed host [default: none]",
    ),
    Opt::model(
        "--devices",
        "<LIST>",
        "Devices to use, by the driver's index: 0,1 (CUDA's, HIP's, or the Vulkan loader's on \
         Vulkan); a device of a class this build does not run is skipped [default: all]",
    )
    .heading(
        "Where the model goes. What is left out is decided from the devices and the model, \
         and the log says how.",
    ),
    Opt::model(
        "--backend",
        "<NAME>",
        "cuda: the devices run through CUDA (the GPU classes it was tested on)\n\
         hip: AMD's cards run through ROCm (in a build with kernels for them; \
         RDNA 3 and RDNA 2 are for testers)\n\
         vulkan: the devices run through the Vulkan backend: every GPU with a Vulkan driver, \
         Intel and integrated ones tried on one device; one device, or a split by layers over \
         several (a mixture on AMD's drivers stays on one card)\n\
         [default: cuda where the CUDA driver reports a device of a class this build runs; \
         else hip where every card is an RDNA 4 card the build has kernels for; else vulkan]",
    )
    .choices(&["cuda", "hip", "vulkan"]),
    Opt::model(
        "--split",
        "<KIND>",
        "single: one device holds the model\n\
         tensor: every device holds a slice of every block; of a mixture the first device holds \
         the streams and the attention, the others shares of the recurrent heads and of the \
         experts; refused on Vulkan, and for a mixture on HIP and where its experts are \
         narrower than the model\n\
         layer: every device holds a range of blocks; a mixture times a few ranges at load and \
         keeps the fastest, unless --shares names them\n\
         [default: single on one device. A dense model: single if one device holds it with the \
         context named (8192 tokens without --context), else tensor, or layer on Vulkan. A \
         mixture: tensor on two CUDA devices that can write each other's memory (peer access), \
         else layer; with --split tensor and no peer access the devices exchange through \
         page-locked host memory. On three or more devices, on HIP and on Vulkan a mixture goes \
         layer; Vulkan on AMD's drivers keeps it on one card. On two or more devices the first \
         start compares the ways with the main card alone and keeps the fastest]",
    )
    .choices(&["single", "tensor", "layer"]),
    Opt::model(
        "--shares",
        "<LIST>",
        "Each device's share of the weights under a split: 0.625,0.375. For a mixture of \
         experts only with --split layer, where it names each device's share of the layers \
         [default: by the copy rate measured at load, as far as their memory allows; for a \
         mixture's layers the fastest of a few splits timed at \
         load (10 to 15 s at the first load, then remembered for the same model, cards and \
         binary), or where none fits the split that follows the devices' memory]",
    ),
    Opt::model(
        "--context",
        "<TOKENS>",
        "Tokens of sequence state held for all sequences together; one request holds at \
         most this or the model's own context (--max-request-context may raise that past the \
         model's own, with YaRN). A model with full attention holds them in VRAM; one whose attention has an indexer (the qwen4 models) keeps its K and V in RAM inside \
         --ram and its indexer's keys in VRAM. A context whose K and V take more RAM than the \
         default gives them loads with a warning that says what is left for the experts and \
         the prompt cache [default: the smaller of the model's default context (262144 for \
         Qwen4 35B-A3B and Muse Glimmer 1.5 30B; the model's own for the others), its own \
         context and what memory holds, as far as VRAM holds it, or the indexer's keys; \
         with a named --parallel N the default grows to 65536 per sequence where that is \
         more (Muse Glimmer is 524288 with --parallel 8); with an indexer also as far as RAM \
         holds its K and V beside the tier of experts, at least half of the free RAM]",
    )
    .heading("Sequence state."),
    Opt::model(
        "--parallel",
        "<N>",
        "Sequences that run at once; each takes memory for its recurrent state, further \
         requests wait [default: 4]",
    ),
    Opt::model(
        "--kv",
        "<FORMAT>",
        "Storage format of K and V: f16, q8, q7, q6, q5 or q4, or two names (K,V); every \
         model takes every format. The formats from q7 on store a tile of 128 cells relative \
         to its mean and keep the first tile and the newest cells exact [default: q8]",
    ),
    Opt::server(
        "--vram",
        "<SIZE>",
        "The most VRAM the engine may hold on a device, all loaded models together and \
         everything the driver counts for it there (its context and the kernels' code too; on \
         Vulkan devices what the kernel and the driver count for the process): \
         one size for every device it uses (10G), or a size for each device by the driver's \
         number (0:10G,1:11G; a device not named has no cap). Every plan keeps under it: \
         weights, K and V, the expert slots of a mixture of experts, step buffers, drafters and \
         the image tower. A device with a cap keeps no reserve [default: no cap; a device that \
         drives a display, or on which other programs hold memory, keeps a reserve for them, \
         and the engine gives the expert slots of a mixture of experts back when their memory \
         grows]",
    )
    .heading("Device memory."),
    Opt::model(
        "--ram",
        "<SIZE>",
        "The most RAM the whole engine may use, such as 16G or 512M, for all loaded models \
         together; ram in a model's section of a preset file is that model's part of it, \
         and a model without one takes what is left. What the engine needs to run is taken \
         from it first (checkpoints of recurrent state, one for each request that can run at \
         once and two more; with --cache three, and the pages that state passes \
         through on its way to the drive and back); the rest is \
         for the experts of a mixture of experts that have no slot in VRAM, and then for \
         the prompt cache in RAM: the K and V that left the devices and the checkpoints of \
         recurrent state that let a conversation continue from what was computed. Below the \
         limit the engine holds what the machine has available less a small headroom, and \
         gives memory back when other programs need it, the prompt cache first [default: \
         all the machine has, or the memory limit of the server's control group where that \
         is lower]",
    )
    .heading("Host memory."),
    Opt::model(
        "--cache",
        "<DIR>",
        "A directory in which the engine keeps the state of what it has computed (K and V, \
         and checkpoints of recurrent state), so that a prompt that starts with it resumes \
         from there after the state has left RAM, after the model was unloaded and after a \
         restart: recommended for agents and long conversations, on a drive with room. \
         Texts of 2048 tokens and more are written when they leave RAM, and what \
         RAM and the devices hold when the model is unloaded or the server stops; a store \
         fits one model file with its formats and split, and the directory may be shared by \
         all models. A mixture of experts keeps the usage profile of its experts there, \
         which fills its tiers at the next start [default: none, and nothing is written; \
         the profiles are then kept in $XDG_CACHE_HOME/ares, else in ~/.cache/ares]",
    )
    .heading("Prompt cache on SSD, below the one in RAM."),
    Opt::model(
        "--cache-size",
        "<SIZE>",
        "The most that directory may take, such as 64G; what was used least recently goes \
         first [default: 32G]",
    ),
    Opt::model(
        "--cache-write-budget",
        "<SIZE>",
        "The most the prompt cache writes to SSD in a day, such as 20G, to spare a drive that \
         wears: the day counts what every model wrote to the --cache directory, over unloads \
         and restarts; once written, it keeps only what RAM holds until the oldest of it is a \
         day old, and still reads what the drive has [default: no limit]",
    ),
    Opt::model(
        "--lora",
        "<FILE>",
        "A LoRA adapter in llama.cpp's GGUF format (general.type = adapter, \
         adapter.type = lora, tensors named after the model's with .lora_a and .lora_b). \
         May be given several times or as a comma-separated list; each adapter starts with \
         scale 1 and can be scaled per request in the lora field or changed at \
         /lora-adapters [default: none]",
    )
    .repeats()
    .heading("LoRA adapters."),
    Opt::model(
        "--lora-scaled",
        "<FILE:SCALE>",
        "A LoRA adapter with its starting scale, as FILE:SCALE; several separated by commas \
         or given by repeating the option [default: none]",
    )
    .repeats(),
    Opt::model(
        "--lora-init-without-apply",
        "",
        "Load the LoRA adapters with scale 0, without applying them until a request or \
         /lora-adapters sets a scale [default: off]",
    )
    .switch(None),
    Opt::model(
        "--drafters",
        "<LIST>",
        "The model drafters that take part, by their kind: mtp (the model's MTP block, from \
         the model file or fetched), dflash (the model's DFlash2 drafter, fetched) or none; a \
         file name is a drafter from a file of its own, an MTP block or a DFlash2 drafter, by \
         the architecture the file names. What is named drafts. A drafter is written in 4 and in \
         2 bits at its first load, the one that is kept is chosen by the acceptance measured, and \
         kept in --models-dir. The n-gram drafter takes part with them and never alone; with none the \
         server does not speculate. The length of a draft and whose it is are chosen for every \
         step from the price of a step and the acceptance measured [default: what the \
         model has. The first load with the devices and options at hand measures the MTP block, \
         the DFlash2 drafter, both together and none, for at most 8 minutes, and keeps what is \
         fastest; a model that has one drafter drafts with it where it pays; a file whose MTP \
         block is older does not draft with it]",
    )
    .heading("Drafts and steps."),
    Opt::model(
        "--batch-size",
        "<ROWS>",
        "Most rows of prompt in one step while a prompt is read alone. Above --ubatch-size \
         only for a mixture of experts: its expert slots in VRAM lend the room for the step's \
         rows for its time, and every expert is read once a step, not once per --ubatch-size \
         rows. With K and V in f16 or q8 and no DFlash drafter such a step is read layer by \
         layer, and a request that arrives waits for a piece of \
         it; otherwise it waits for the step in flight [default: for a mixture of experts 32768 \
         layer by layer, else 8192, as far as the slots can lend the room; for a dense \
         model --ubatch-size]",
    )
    .short("-b"),
    Opt::model(
        "--ubatch-size",
        "<ROWS>",
        "Most rows of a step in the memory the model keeps for good, and of a piece of \
         prompt while another request waits. For a mixture of experts, more than the devices \
         would give does not raise either: it asks for the width of the micro-batches a \
         prompt read alone runs in (no wider than --batch-size), whose scratch is VRAM the \
         expert slots lend for the prompt and give back after it, and the model keeps the \
         devices' rows [default: what a thirty-second of the smaller device's \
         memory holds for a mixture of experts; for a dense model 512, or 1024 where that \
         reads prompts faster and the context leaves the VRAM for it and --ram the memory it \
         locks]",
    )
    .short("-ub"),
    Opt::model(
        "--window",
        "<ROWS>",
        "Most rows of one sequence's window, its newest token and the drafts verified with \
         it, at least 2; a mixture of experts takes at most 8. The room for them is VRAM \
         (about 5 MiB a row for the 27B, for every sequence) [default: 8 for a dense model, \
         the rows one launch of the few-row weight kernels takes; 4 for a mixture of experts, \
         where a rejected draft costs what a token costs]",
    ),
    Opt::model(
        "--draft-vocab",
        "<FILE>",
        "Token ids (one per line) the model drafters (mtp and dflash) may propose: a shorter \
         list makes a draft cheaper [default: every token whose head row is on the drafters' \
         device]",
    ),
    Opt::model(
        "--draft-device",
        "<DEVICE or head>",
        "The device the model drafter (dflash) of a mixture runs on, one the model does not use: \
         a number or a name (CUDA1), of the model's backend. Its weights, keys and values and \
         buffers lie there; the rows it reads go there and its drafts come back. head: beside \
         the model's output head [default: measured at the first load where --devices leaves a \
         device unused, else beside the head]",
    ),
    Opt::model(
        "--ngram-table",
        "<FILE or TYPE>",
        "For a model with an n-gram table (Qwen4 35B-A3B): the table to read in place of the one \
         in the model's files, a GGUF that holds that one tensor, per_layer_token_embd.weight. \
         Its own precision is used (BF16, FP8, Q8_0, Q5_1, IQ4_NL), and the quant's second file, \
         where it holds only the table, need not be there. For a model by name a type (bf16, \
         q8_0, q5_1, iq4_nl) names the table of that type that unsloth ships, which is fetched \
         in place of the quant's own. RAM and VRAM stay as they are: rows are read from the \
         file as a token needs them. The usage profile, the prompt cache on the SSD and the \
         drafters are kept for the table too [default: the model's own]",
    ),
    Opt::model(
        "--expert-prune",
        "<RULE:RANK>",
        "For a mixture of experts: what a step does with a pick whose expert only the SSD \
         holds, from the RANK-th pick of a row on (1 the strongest), instead of waiting for \
         the drive. skip leaves it out, router takes the router's next best expert that VRAM \
         or RAM holds, similar the one most like it there (from a table of the model file \
         kept beside the usage profile). Changes the output; similar:8 touches the 8th to \
         10th of ten picks [default: off]",
    ),
    Opt::model(
        "--mtp-window",
        "<on|off>",
        "For a mixture of experts with an MTP block (Qwen4 35B-A3B, Flash-Next): on lets its \
         links past the indexer's first 2 051 cells attend over the newest cells of a \
         sequence instead of the indexer's picks, as wide a window as the load measures to \
         cost a link no more, held in VRAM by copies of far blocks where they pay. On the 35B \
         it drafted no faster from 128K to 508K tokens [default: off]",
    ),
    Opt::model(
        "--mmproj",
        "<FILE or NAME>",
        "The projector the model reads images through: the mmproj GGUF of its image tower \
         beside the model file, or the name of a model by name whose image projector is in \
         Ares's table (Mistral 5 Nano's, fetched into --models-dir). Images come in requests as \
         data URLs (image_url, Anthropic image blocks, input_image); remote URLs are not fetched \
         [default: none, images are refused]",
    )
    .heading("Images."),
    Opt::model(
        "--mmproj-weights",
        "<ram|vram>",
        "Where the projector's weights stay between images: ram, page-locked inside --ram \
         and uploaded block by block for every new image, or vram, which the context gives \
         up (about 0.9 GiB for Qwen's, 3.6 GiB for Mistral 5 Nano's) [default: ram]",
    ),
    Opt::model(
        "--image-max-tokens",
        "<ROWS>",
        "The most rows (tokens) one image becomes, 8 to 4096; a larger image is shrunk to \
         fit. Mistral 5 Nano's have a token more at the end of each line but the last, which \
         comes on top. The VRAM of the tower's scratch follows it (about 340 MiB at 4096 for \
         Qwen's projector) [default: the projector's: 4096 for Qwen's and 1024 for Muse \
         Glimmer's, as llama.cpp, and 3025 for Mistral 5 Nano's, where llama.cpp stops at 2116]",
    ),
    Opt::model(
        "--chat-var",
        "<NAME=VALUE>",
        "A variable of the model's chat template, such as add_vision_id=true; may be given \
         several times",
    )
    .repeats()
    .heading("Prompts."),
    Opt::model(
        "--chat-template-file",
        "<FILE>",
        "A chat template (Jinja) that takes the place of the model file's, for every \
         conversation [default: the model file's]",
    ),
    Opt::model(
        "--queue",
        "<N>",
        "The most requests that may wait for a sequence while --parallel run; one more is \
         refused with 503 and Retry-After, or one waiting of a worse priority in its place \
         [default: no limit, a request waits until it runs]",
    )
    .heading("The line of requests."),
    Opt::model(
        "--generation-floor",
        "<TOKENS/S>",
        "The rate every generating request keeps while a prompt is read beside it; the \
         prompt gets the rest of the devices' time, and at least half. 0 reads prompts at \
         once (a request that generates then gets a token per step of prompt), except \
         behind a better priority: a prompt of a worse priority than a generating request \
         gets a third of the time at most, whatever this says [default: 15]",
    ),
    Opt::model(
        "--watchdog",
        "<SECONDS>",
        "The longest one step may take, the warm-up's too, before the engine is taken for \
         stuck: every request gets 503 with the reason and the server restarts in place; 0 \
         watches nothing [default: 600]",
    ),
    Opt::model(
        "--step-profile",
        "<STEPS>",
        "Log a profile of the steps every STEPS steps of a device: the host's time recording \
         and waiting; on Vulkan also the device's time in commands and between them, the \
         submissions and the longest kernels. It costs the device a little time between \
         commands [default: none]",
    ),
    Opt::model(
        "--reasoning",
        "<on|off|auto>",
        "Whether the model thinks before it answers: auto leaves it to the chat template \
         [default: auto]",
    )
    .short("-rea")
    .heading(
        "Thinking, under the names llama-server gives these. A request can change each of \
         them for itself: enable_thinking and the other variables in chat_template_kwargs, \
         reasoning_effort, reasoning_format; its budget is among the defaults of the fields \
         below.",
    ),
    Opt::model(
        "--reasoning-format",
        "<FORMAT>",
        "none: the thinking stays in content, tags and all\n\
         auto: the thinking goes to reasoning_content, in streamed deltas too\n\
         [default: auto]",
    )
    .choices(&["none", "auto"]),
    Opt::model(
        "--reasoning-effort",
        "<LEVEL>",
        "A level the chat template knows, such as low or medium, or default to leave it to \
         the template [default: default]",
    ),
    Opt::model(
        "--reasoning-preserve",
        "",
        "Whether the thinking of earlier turns stays in the prompt, as a client sends it back \
         in reasoning_content: it must for a conversation to continue from what was computed \
         [default: on]",
    )
    .switch(Some("--no-reasoning-preserve")),
    field!(
        "--temperature",
        temperature,
        number,
        "<T>",
        "a number from 0 on (0 picks the best token)",
        "0 picks the most probable token [default: the model file's, else 0]"
    )
    .heading(
        "What a request gets for a field it leaves out. An option has the name of the field \
         with dashes (--top-p for top_p), and a request's own value always holds. The \
         defaults named here are the option, else the model file's general.sampling.* key, \
         else the engine's own.",
    ),
    field!(
        "--top-k",
        top_k,
        count,
        "<N>",
        "a number of tokens, 0 for no cut",
        "Keep the N most probable tokens, 0 for all [default: the model file's, else 0]"
    ),
    field!(
        "--top-p",
        top_p,
        number,
        "<P>",
        "a number above 0 and at most 1 (1 cuts nothing)",
        "Keep the most probable tokens that hold P of the probability, 1 for all \
         [default: the model file's, else 1]"
    ),
    field!(
        "--min-p",
        min_p,
        number,
        "<P>",
        "a number from 0 to 1 (0 cuts nothing)",
        "Drop tokens less than P times as probable as the best, 0 for none \
         [default: the model file's, else 0]"
    ),
    field!(
        "--typical-p",
        typical_p,
        number,
        "<P>",
        "a number above 0 and at most 1 (1 cuts nothing)",
        "Locally typical sampling, 1 is off [default: 1]"
    ),
    field!(
        "--top-n-sigma",
        top_n_sigma,
        number,
        "<N>",
        "a number (0 or less cuts nothing)",
        "Keep the tokens within N standard deviations of the best logit, 0 is off \
         [default: 0]"
    ),
    field!(
        "--xtc-probability",
        xtc_probability,
        number,
        "<P>",
        "a number from 0 to 1 (0 is off)",
        "XTC: the chance that the most probable tokens are removed [default: 0, off]"
    ),
    field!(
        "--xtc-threshold",
        xtc_threshold,
        number,
        "<P>",
        "a number from 0 to 1",
        "XTC: the probability from which a token is one of them [default: 0.1]"
    ),
    field!(
        "--dynatemp-range",
        dynatemp_range,
        number,
        "<R>",
        "a number from 0 on (0 is off)",
        "A temperature that moves by R around --temperature with the entropy [default: 0, \
         off]"
    ),
    field!(
        "--dynatemp-exponent",
        dynatemp_exponent,
        number,
        "<E>",
        "a number from 0 on",
        "The exponent of that move [default: 1]"
    ),
    field!(
        "--repeat-penalty",
        repeat_penalty,
        number,
        "<N>",
        "a number above 0 (1 changes nothing)",
        "Lowers the logits of the tokens that stand in the last --repeat-last-n tokens by \
         this factor, 1 is off [default: 1]"
    ),
    field!(
        "--presence-penalty",
        presence_penalty,
        number,
        "<N>",
        "a number from -2 to 2",
        "Subtracted from the logits of those tokens once [default: 0]"
    ),
    field!(
        "--frequency-penalty",
        frequency_penalty,
        number,
        "<N>",
        "a number from -2 to 2",
        "Subtracted from the logits of those tokens for every time they stand there \
         [default: 0]"
    ),
    field!(
        "--repeat-last-n",
        repeat_last_n,
        count,
        "<N>",
        "a number of tokens from 0 to 1024 (0 switches the three penalties off)",
        "The tokens the three penalties look at, at most 1024, 0 switches them off \
         [default: 64]"
    ),
    field!(
        "--dry-multiplier",
        dry_multiplier,
        number,
        "<N>",
        "a number from 0 on (0 is off)",
        "DRY, the penalty for a token that would repeat a sequence: its strength \
         [default: 0, off]"
    ),
    field!(
        "--dry-base",
        dry_base,
        number,
        "<N>",
        "a number from 0 on",
        "DRY's base, which the penalty grows by with the length of the repeat [default: 1.75]"
    ),
    field!(
        "--dry-allowed-length",
        dry_allowed_length,
        count,
        "<N>",
        "a number of tokens up to 1024",
        "The longest repeat DRY lets pass [default: 2]"
    ),
    field!(
        "--dry-penalty-last-n",
        dry_penalty_last_n,
        count,
        "<N>",
        "a number of tokens up to 1024",
        "The tokens DRY looks back on [default: 64]"
    ),
    field!(
        "--dry-sequence-breakers",
        dry_sequence_breakers,
        strings,
        "<JSON>",
        "a JSON array of strings, such as [\"\\n\", \":\"]",
        "The strings a repeated sequence does not reach across, as a JSON array \
         [default: [\"\\n\", \":\", \"\\\"\", \"*\"]]"
    ),
    field!(
        "--mirostat",
        mirostat,
        version,
        "<0|1|2>",
        "0 (off), 1 or 2",
        "Mirostat in place of the other samplers [default: 0, off]"
    ),
    field!(
        "--mirostat-tau",
        mirostat_tau,
        number,
        "<N>",
        "a number above 0",
        "Mirostat's target surprise [default: 5]"
    ),
    field!(
        "--mirostat-eta",
        mirostat_eta,
        number,
        "<N>",
        "a number from 0 on",
        "Mirostat's rate [default: 0.1]"
    ),
    field!(
        "--samplers",
        samplers,
        order,
        "<LIST>",
        "names of samplers separated by commas, penalties and dry before the others and once \
         each, at most 16 others (penalties,dry,top_n_sigma,top_k,typ_p,top_p,min_p,xtc,\
         temperature)",
        "The samplers that apply and their order, by name [default: \
         penalties,dry,top_n_sigma,top_k,typ_p,top_p,min_p,xtc,temperature]"
    ),
    field!(
        "--seed",
        seed,
        seed,
        "<N>",
        "a whole number from 0 on (without the option every request draws its own)",
        "The seed of a request that names none, which then draws the same for the same \
         prompt; a request asks for a draw of its own with seed -1 [default: a new one for \
         every request]"
    ),
    field!(
        "--reasoning-budget-tokens",
        reasoning_budget_tokens,
        count,
        "<N>",
        "a number of tokens of thinking, after which the thinking is ended",
        "The most tokens the thinking of a reply may take: then the budget's message and the \
         end of the thinking are written, and the answer follows [default: none, no budget]"
    ),
    field!(
        "--reasoning-budget-message",
        reasoning_budget_message,
        text,
        "<TEXT>",
        "a text written before the end of the thinking when its budget is spent",
        "What is written before the end of the thinking when its budget is spent \
         [default: none]"
    ),
    field!(
        "--reasoning-loop-tokens",
        reasoning_loop_tokens,
        count,
        "<N>",
        "a number of tokens, 0 for no such check, and at least twice --reasoning-loop-period",
        "The tokens of thinking that, all going round one cycle, end it (as a spent budget \
         ends it): the guard against a loop; 0 looks for none [default: 512]"
    ),
    field!(
        "--reasoning-loop-period",
        reasoning_loop_period,
        count,
        "<N>",
        "a number of tokens from 1 to 1024, at most half of --reasoning-loop-tokens",
        "The longest cycle, in tokens, that counts as a loop in the thinking [default: 64]"
    ),
    field!(
        "--reasoning-loop-passages",
        reasoning_loop_passages,
        number,
        "<SHARE>",
        "a number from 0 (not looked for) to 1",
        "Also look for whole passages that come again in the thinking, whatever the length of \
         their cycle: the thinking is ended when this share of its last 1024 tokens lies in \
         passages of 16 tokens that it has three times or more. It can take repeated code or a \
         table for a loop [default: 0, not looked for]"
    ),
    field!(
        "--repeat-run-tokens",
        repeat_run_tokens,
        count,
        "<N>",
        "a number of tokens, 0 for no such check",
        "The times one token in a row that end a reply, as a limit of tokens would (in the \
         answer of a model that thinks); 0 looks for none [default: 256]"
    ),
    Opt::model(
        defaults::MAX_TOKENS,
        "<N>",
        "The limit of tokens for a request that names none (max_tokens, \
         max_completion_tokens, max_output_tokens, n_predict) [default: none, a reply ends \
         when the model ends it or the context is full]",
    )
    .heading("The length of a reply."),
    Opt::model(
        defaults::MAX_TOKENS_LIMIT,
        "<N>",
        "The most tokens of any reply: a request that asks for more gets this many, and its \
         response says so in the header x-ares-max-tokens-limit; a request that names no \
         limit gets --max-tokens or, without it, this [default: none]",
    ),
    Opt::model(
        "--max-request-context",
        "<TOKENS>",
        "The most context one request may hold, its prompt and reply together, whatever its \
         max_tokens says: a bound of the server that requests do not set and that never raises \
         what the pool allows. Past the model's own context it turns YaRN on: a request may \
         then hold up to it, within --context, under positions scaled by the factor that \
         reaches it, which the load warns of. A prompt of this many tokens or more is refused \
         (400, context_length_exceeded, naming it), a reply ends with length when prompt and \
         reply reach it, and truncation auto cuts to it. It reserves nothing: --context \
         divided by the agents that must run side by side keeps that many requests inside the \
         pool, as one long conversation cannot take it all. /v1/models and /props tell it as \
         the context length [default: none, a request may hold the whole context]",
    ),
    Opt::server(
        "--log-format",
        "<text|json>",
        "text: lines for people\n\
         json: the full log, one JSON object a line, for collectors\n\
         [default: text]",
    )
    .heading("The log."),
    Opt::server(
        "--log-file",
        "<FILE>",
        "Append the full log to this file, with every detail, for a report of a problem; standard \
         error keeps the short form [default: none]",
    ),
    Opt::server(
        "--log-text",
        "",
        "The prompt and the reply of every request go into the log as well; without it the \
         log holds neither",
    )
    .switch(None),
    Opt::command(
        "--self-check",
        "<quick|full>",
        "Check this machine instead of serving: its GPUs, CPU, RAM and drive, the kernels \
         and the small model against the CPU on every device, and fixed benchmarks of the \
         models found. Writes a JSON report and a summary for a hardware report; nothing is sent \
         anywhere. quick takes a few minutes, full adds contexts of 32k tokens and repeats. \
         Besides the two options below it takes only --models-dir, --ram, --vram, --devices, \
         --log-format and --log-file (the log goes beside the report without one)",
    )
    .heading("The self-check, on the command line only."),
    Opt::command(
        "--self-check-models",
        "<LIST>",
        "Directories and model files the self-check looks in, separated by commas \
         [default: the current directory]",
    ),
    Opt::command(
        "--self-check-out",
        "<FILE>",
        "The JSON report of the self-check; the summary goes beside it with .md \
         [default: ares-self-check-<date>-<time>.json]",
    ),
];

/// The option that is written `name` on the command line (`--context`,
/// `-rea`, `--no-reasoning-preserve`), and how this spelling is written.
pub fn find(name: &str) -> Option<(&'static Opt, Kind)> {
    OPTIONS.iter().find_map(|opt| {
        let kind = match opt.value {
            Some(_) => Kind::Value,
            None => Kind::Switch(true),
        };
        if opt.flag == name || opt.short == Some(name) {
            Some((opt, kind))
        } else if opt.off == Some(name) {
            Some((opt, Kind::Switch(false)))
        } else {
            None
        }
    })
}

/// The option of a model that is written `name` on the command line: its one
/// name, under which [`set`] takes it, and how this spelling is written.
/// `None` for anything else, an option of the server among it.
pub fn lookup(name: &str) -> Option<(&'static str, Kind)> {
    find(name).filter(|(opt, _)| opt.scope == Scope::Model).map(|(opt, kind)| (opt.flag, kind))
}

/// The name of the option `--keys`, removed: the indexer's pooled keys are always f16. A
/// deliberate exception to "an unknown option is an error": a command line, an environment, a
/// configuration file or a preset of the time the option existed still starts. It is neither
/// listed nor parsed; each place that names it is noted, and the server logs one line for it.
pub const RETIRED_KEYS: &str = "keys";

thread_local! {
    static IGNORED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Notes that `place` (`--keys`, `ARES_KEYS`, `file.ini:3`) named the removed option.
pub fn ignore_retired(place: impl Into<String>) {
    IGNORED.with(|list| list.borrow_mut().push(place.into()));
}

/// The places noted since the last call, for the log.
pub fn take_ignored() -> Vec<String> {
    IGNORED.with(|list| std::mem::take(&mut *list.borrow_mut()))
}

/// The option a key of a file names (`context`). `unknown` says, for a key
/// that is no option and no name of llama-server's, where the keys are
/// listed.
pub fn of_key(name: &str, unknown: &str) -> Result<&'static Opt, String> {
    match find(&format!("--{name}")) {
        Some((opt, Kind::Switch(false))) => Err(format!(
            "'{name}' is the command line's way to switch {0} off: write {0} = false",
            opt.key()
        )),
        Some((opt, _)) => Ok(opt),
        None => {
            // The field of a request, written as the request writes it.
            let dashed = name.replace('_', "-");
            if dashed != name && find(&format!("--{dashed}")).is_some() {
                return Err(format!(
                    "Ares has no option '{name}': the key is '{dashed}', with dashes"
                ));
            }
            Err(match other_name(name) {
                Some(hint) => format!("Ares has no option '{name}': {hint}"),
                None => format!("Ares has no option '{name}' ({unknown})"),
            })
        }
    }
}

/// What to write instead of an option of llama-server that Ares has under
/// another name, or does not have because it has nothing to choose there.
/// `name` is the key, the name without dashes.
pub fn other_name(name: &str) -> Option<&'static str> {
    Some(match name {
        "c" | "ctx-size" => "the context is 'context', in tokens for all sequences together",
        "np" => "the sequences that run at once are 'parallel'",
        "dev" | "device" => "the devices are 'devices', by the driver's numbers (0,1)",
        "sm" | "split-mode" => "the split is 'split' (single, tensor or layer)",
        "ts" | "tensor-split" => "the shares of a split are 'shares'",
        "hf" | "hfr" | "hf-repo" | "hff" | "hf-file" | "mu" | "model-url" => {
            "a model by name is 'model' (qwen3.8-27b, qwen3.8-flash-next, qwen4-35b-a3b, \
             muse-glimmer, mistral-5-nano), and its quant 'quant'; \
             another file is downloaded by hand and named by its path"
        }
        "ctk" | "ctv" | "cache-type-k" | "cache-type-v" => {
            "the formats of K and V are 'kv' (one name, or two for K and V: q5,q5)"
        }
        "chat-template-kwargs" => {
            "a variable of the chat template is 'chat-var' (chat-var = reasoning_effort=medium), \
             once for every variable"
        }
        "spec-type" => "the drafters are 'drafters' (mtp or none)",
        "spec-draft-vocab" => "the draft vocabulary is 'draft-vocab'",
        "spec-draft-n-max" | "draft-max" => {
            "the room for drafts is 'window', the rows of one sequence's window; how long a \
             draft is, is chosen for every step"
        }
        "no-mmproj-offload" | "mmproj-offload" => {
            "where the projector's weights stay is 'mmproj-weights' (ram, the default, or vram)"
        }
        "image-min-tokens" => "an image becomes at least 8 rows, as in llama.cpp",
        "cache-ram" => "the RAM the engine may use, its caches included, is 'ram'",
        "cache-disk" => "the directory of the prompt cache on SSD is 'cache'",
        "cache-disk-size" => "the most the prompt cache takes on SSD is 'cache-size'",
        "ctx-checkpoints" | "checkpoint-root" | "checkpoint-spread" | "cache-save-min" => {
            "the engine places its checkpoints and decides what of them is kept and written"
        }
        "sleep-idle-seconds" => "the time a model may stay idle is 'idle-unload'",
        "a" | "alias" => "more ids of a model are 'aliases'",
        "models-max" => {
            "nothing counts the loaded models: one is unloaded when another needs its memory"
        }
        "ple" => "the n-gram table of another file is 'ngram-table'",
        "stop-timeout" => "an unload writes nothing and waits for nothing but running requests",
        "ngl" | "gpu-layers" | "n-gpu-layers" => "all of a model is on the devices",
        "fa" | "flash-attn" | "jinja" => "that is always on",
        // The defaults of the sampler: a key is the field of a request, with
        // dashes.
        "temp" => "the temperature of a request that names none is 'temperature'",
        "top-nsigma" => "that default is 'top-n-sigma' (0 is off)",
        "typical" => "that default is 'typical-p'",
        "dynatemp-exp" => "that default is 'dynatemp-exponent'",
        "mirostat-lr" => "mirostat's rate is 'mirostat-eta'",
        "mirostat-ent" => "mirostat's target is 'mirostat-tau'",
        "dry-sequence-breaker" => {
            "DRY's breakers are 'dry-sequence-breakers', all of them in one JSON array \
             ([\"\\n\", \":\"])"
        }
        "sampler-seq" | "sampling-seq" => {
            "the order of the samplers is 'samplers', by their names \
             (penalties,dry,top_k,top_p,min_p,temperature)"
        }
        "s" => "the seed of a request that names none is 'seed'",
        "reasoning-budget" => {
            "the budget of thinking tokens of a request that names none is \
             'reasoning-budget-tokens'"
        }
        "n" | "predict" | "n-predict" => {
            "the limit of tokens for a request that names none is 'max-tokens'; \
             'max-tokens-limit' is the most any request gets"
        }
        "ignore-eos" => {
            "a reply that does not end is what a request asks for (ignore_eos), not a default \
             of a model"
        }
        "l" | "logit-bias" => "a logit bias is a request's (logit_bias); a model has no default",
        "adaptive-target" | "adaptive-decay" => "adaptive-p is not built",
        _ => return None,
    })
}

fn invalid(flag: &'static str, value: &str, expected: &'static str) -> Invalid {
    Invalid { flag, value: value.to_owned(), expected }
}

fn number<T: std::str::FromStr>(
    flag: &'static str,
    value: &str,
    expected: &'static str,
) -> Result<T, Invalid> {
    value.trim().parse().map_err(|_| invalid(flag, value, expected))
}

fn list<T: std::str::FromStr>(
    flag: &'static str,
    value: &str,
    expected: &'static str,
) -> Result<Vec<T>, Invalid> {
    value.split(',').map(|item| number(flag, item, expected)).collect()
}

/// The model drafters of `--drafters`: names separated by commas. `mtp` is
/// the model's MTP block, `dflash` its DFlash drafter, `none` (alone) is no
/// drafter, anything else is the file of a drafter.
fn drafters(value: &str) -> Result<Vec<Drafter>, Invalid> {
    let expected = "mtp, dflash, none, or a drafter file; several separated by commas";
    if value.trim() == "none" {
        return Ok(Vec::new());
    }
    let mut list = Vec::new();
    for name in value.split(',').map(str::trim) {
        let drafter = match name {
            "" | "none" => return Err(invalid("--drafters", value, expected)),
            "mtp" => Drafter::Mtp,
            "dflash" => Drafter::Dflash,
            file => Drafter::File(PathBuf::from(file)),
        };
        if list.contains(&drafter) {
            return Err(invalid("--drafters", value, expected));
        }
        list.push(drafter);
    }
    Ok(list)
}

/// `--expert-prune`: `off`, or a rule and the rank from which it may touch a
/// pick (`skip:8`, `router:8`, `similar:1`).
fn expert_prune(value: &str) -> Result<Option<ExpertPrune>, Invalid> {
    let expected = "off, or skip, router or similar with the rank from which a pick may be \
                    touched (similar:8)";
    if value.trim() == "off" {
        return Ok(None);
    }
    let (rule, rank) =
        value.split_once(':').ok_or_else(|| invalid("--expert-prune", value, expected))?;
    let rule = match rule.trim() {
        "skip" => ares_cuda::PruneRule::Skip,
        "router" => ares_cuda::PruneRule::Router,
        "similar" => ares_cuda::PruneRule::Similar,
        _ => return Err(invalid("--expert-prune", value, expected)),
    };
    let from_rank: u32 = number("--expert-prune", rank, expected)?;
    if from_rank == 0 {
        return Err(invalid("--expert-prune", value, expected));
    }
    Ok(Some(ExpertPrune { rule, from_rank }))
}

/// A variable of the chat template: a JSON value where the text is one
/// (`false`, `3`, `"x"`), the text itself otherwise (`medium`).
fn chat_variable(value: &str) -> Result<(String, Json), Invalid> {
    let expected = "NAME=VALUE";
    let (name, value) =
        value.split_once('=').ok_or_else(|| invalid("--chat-var", value, expected))?;
    if name.is_empty() {
        return Err(invalid("--chat-var", value, expected));
    }
    let value = serde_json::from_str(value).unwrap_or_else(|_| Json::String(value.to_owned()));
    Ok((name.to_owned(), value))
}

/// Sets a variable of the chat template; the later setting of a name wins, as
/// on any command line.
fn set_chat_variable(load: &mut LoadOptions, name: &str, value: Json) {
    load.chat_variables.retain(|(known, _)| known != name);
    load.chat_variables.push((name.to_owned(), value));
}

/// What `--ngram-table` names: a type of the tables a model by name has where the value is the name
/// of one (any case of letters, `q8_0`), else a file.
fn ngram_table(value: &str) -> plan::NgramTable {
    let value = value.trim();
    let tables = ares_hub::table::models().iter().flat_map(|model| model.tables);
    match tables.map(|table| table.ty).find(|ty| ty.name().eq_ignore_ascii_case(value)) {
        Some(ty) => plan::NgramTable::Type(ty),
        None => plan::NgramTable::File(PathBuf::from(value)),
    }
}

/// Sets the option `flag` (a name [`lookup`] gave) to `value`. A later
/// setting replaces an earlier one, which is what gives the command line its
/// place over a preset's section, and that its place over the global section.
pub fn set(options: &mut ModelOptions, flag: &'static str, value: &str) -> Result<(), Invalid> {
    let load = &mut options.load;
    match flag {
        "--model" => {
            load.model = PathBuf::from(value);
            load.named = ares_hub::table::named(value);
        }
        "--quant" => {
            if value.trim().is_empty() {
                return Err(invalid("--quant", value, "the name of a quant"));
            }
            load.quant = Some(value.trim().to_owned());
        }
        "--models-dir" => {
            if value.trim().is_empty() {
                return Err(invalid("--models-dir", value, "a directory"));
            }
            load.models_dir = Some(PathBuf::from(value));
        }
        "--devices" => {
            let (ordinals, backend) = crate::plan::device_names(value).map_err(|_| {
                invalid(
                    "--devices",
                    value,
                    "a list of devices by the driver's numbers (0,1) or by name (CUDA0,CUDA1, \
                     ROCm0 or Vulkan0: devices of one backend, either names or numbers; `ares \
                     --list-devices` names them)",
                )
            })?;
            load.devices = Some(ordinals);
            load.device_backend = backend;
        }
        "--backend" => {
            let named = Backend::of_option(value);
            load.backend =
                Some(named.ok_or_else(|| invalid("--backend", value, "cuda, hip or vulkan"))?);
        }
        "--split" => {
            load.split = Some(match value {
                "single" => SplitKind::Single,
                "tensor" => SplitKind::Tensor,
                "layer" => SplitKind::Layer,
                _ => return Err(invalid("--split", value, "single, tensor or layer")),
            });
        }
        "--shares" => {
            let expected = "a list of positive numbers (0.625,0.375)";
            let shares: Vec<f64> = list("--shares", value, expected)?;
            if shares.iter().any(|share| !share.is_finite() || *share <= 0.0) {
                return Err(invalid("--shares", value, expected));
            }
            load.shares = Some(shares);
        }
        "--context" => {
            let expected = "a number of tokens, at least 1";
            let context: u32 = number("--context", value, expected)?;
            if context == 0 {
                return Err(invalid("--context", value, expected));
            }
            load.context = Some(context);
        }
        "--parallel" => {
            let expected = "a number of sequences, at least 1";
            let parallel: u32 = number("--parallel", value, expected)?;
            if parallel == 0 {
                return Err(invalid("--parallel", value, expected));
            }
            load.parallel = Some(parallel);
        }
        "--batch-size" | "--ubatch-size" => {
            let expected = "a number of rows, at least 8";
            let rows: u32 = number(flag, value, expected)?;
            if rows < 8 {
                return Err(invalid(flag, value, expected));
            }
            if flag == "--batch-size" {
                load.batch = Some(rows);
            } else {
                load.ubatch = Some(rows);
            }
        }
        "--kv" => {
            let expected = "a format (f16, q8, q7, q6, q5, q4) or two, for K and V (q8,f16)";
            let formats = value
                .split(',')
                .map(|name| plan::cache_format(name.trim()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid("--kv", value, expected))?;
            load.kv = Some(match formats.as_slice() {
                [both] => (*both, *both),
                [k, v] => (*k, *v),
                _ => return Err(invalid("--kv", value, expected)),
            });
        }
        "--ram" => {
            let expected = "a size such as 16G or 512M";
            load.ram =
                Some(plan::parse_size(value).ok_or_else(|| invalid("--ram", value, expected))?);
        }
        "--cache" => {
            if value.trim().is_empty() {
                return Err(invalid("--cache", value, "a directory"));
            }
            load.cache = Some(PathBuf::from(value));
        }
        "--cache-size" => {
            let expected = "a size such as 64G, at least 1G";
            let size = plan::parse_size(value).filter(|size| *size >= 1 << 30);
            load.cache_size = Some(size.ok_or_else(|| invalid("--cache-size", value, expected))?);
        }
        "--cache-write-budget" => {
            let expected = "a size such as 20G, at least 1G";
            let size = plan::parse_size(value).filter(|size| *size >= 1 << 30);
            load.cache_write_budget =
                Some(size.ok_or_else(|| invalid("--cache-write-budget", value, expected))?);
        }
        "--drafters" => load.drafters = Some(drafters(value)?),
        "--lora" => {
            for item in value.split(',').map(str::trim) {
                if item.is_empty() {
                    return Err(invalid("--lora", value, "adapter files separated by commas"));
                }
                load.loras.push(plan::LoraOption { path: PathBuf::from(item), scale: 1.0 });
            }
        }
        "--lora-scaled" => {
            let expected = "FILE:SCALE, with several separated by commas";
            for item in value.split(',').map(str::trim) {
                let (path, scale) = item
                    .rsplit_once(':')
                    .ok_or_else(|| invalid("--lora-scaled", value, expected))?;
                if path.is_empty() {
                    return Err(invalid("--lora-scaled", value, expected));
                }
                let scale: f32 = number("--lora-scaled", scale, expected)?;
                if !scale.is_finite() {
                    return Err(invalid("--lora-scaled", value, expected));
                }
                load.loras.push(plan::LoraOption { path: PathBuf::from(path), scale });
            }
        }
        "--lora-init-without-apply" => {
            load.lora_init_without_apply = match value {
                "true" => true,
                "false" => false,
                _ => return Err(invalid("--lora-init-without-apply", value, "true or false")),
            };
        }
        "--window" => {
            let expected = "a number of rows, at least 2";
            let rows: u32 = number("--window", value, expected)?;
            if rows < 2 {
                return Err(invalid("--window", value, expected));
            }
            load.window = Some(rows);
        }
        "--draft-vocab" => load.draft_vocabulary = Some(PathBuf::from(value)),
        "--draft-device" => {
            let expected =
                "head, or one device by the driver's number (1) or by name (CUDA1, ROCm1, Vulkan1)";
            if value.trim().eq_ignore_ascii_case("head") {
                load.draft_device = Some(crate::plan::DraftDevice::Head);
            } else {
                let (ordinals, backend) = crate::plan::device_names(value)
                    .map_err(|_| invalid("--draft-device", value, expected))?;
                let [ordinal] = ordinals[..] else {
                    return Err(invalid("--draft-device", value, expected));
                };
                load.draft_device = Some(crate::plan::DraftDevice::Own(ordinal, backend));
            }
        }
        "--mmproj" => {
            if value.trim().is_empty() {
                return Err(invalid("--mmproj", value, "a projector file"));
            }
            load.mmproj = Some(PathBuf::from(value));
        }
        "--ngram-table" => {
            if value.trim().is_empty() {
                return Err(invalid("--ngram-table", value, "a table file or a type"));
            }
            load.ngram_table = Some(ngram_table(value));
        }
        "--mmproj-weights" => {
            load.mmproj_weights = match value {
                "ram" => plan::ProjectorWeights::Ram,
                "vram" => plan::ProjectorWeights::Vram,
                _ => return Err(invalid("--mmproj-weights", value, "ram or vram")),
            };
        }
        "--image-max-tokens" => {
            let rows: u32 = number("--image-max-tokens", value, "a number of rows, 8 to 4096")?;
            if !(plan::IMAGE_MIN_TOKENS..=plan::IMAGE_MAX_TOKENS).contains(&rows) {
                return Err(invalid("--image-max-tokens", value, "a number of rows, 8 to 4096"));
            }
            load.image_max_tokens = Some(rows);
        }
        "--chat-template-file" => {
            if value.trim().is_empty() {
                return Err(invalid("--chat-template-file", value, "a file"));
            }
            load.chat_template = Some(PathBuf::from(value));
        }
        "--queue" => {
            load.queue = Some(number("--queue", value, "a number of requests, 0 or more")?);
        }
        "--generation-floor" => {
            let expected = "a rate in tokens per second, 0 or more";
            let floor: f64 = number("--generation-floor", value, expected)?;
            if !(floor >= 0.0 && floor.is_finite()) {
                return Err(invalid("--generation-floor", value, expected));
            }
            load.generation_floor = Some(floor);
        }
        "--max-request-context" => {
            let expected = "a number of tokens, at least 2";
            let tokens: u32 = number("--max-request-context", value, expected)?;
            if tokens < 2 {
                return Err(invalid("--max-request-context", value, expected));
            }
            load.max_request_context = Some(tokens);
        }
        "--watchdog" => {
            let expected = "a number of seconds, 0 or more (0 watches nothing)";
            load.watchdog = Some(number("--watchdog", value, expected)?);
        }
        "--step-profile" => {
            let expected = "a number of steps, 1 or more";
            let steps: u32 = number("--step-profile", value, expected)?;
            if steps == 0 {
                return Err(invalid("--step-profile", value, expected));
            }
            load.step_profile = Some(steps);
        }
        "--expert-prune" => load.expert_prune = expert_prune(value)?,
        "--mtp-window" => {
            load.mtp_window = match value {
                "on" => true,
                "off" => false,
                _ => return Err(invalid("--mtp-window", value, "on or off")),
            }
        }
        "--chat-var" => {
            let (name, value) = chat_variable(value)?;
            set_chat_variable(load, &name, value);
        }
        "--reasoning" => match value {
            "on" => set_chat_variable(load, "enable_thinking", Json::Bool(true)),
            "off" => set_chat_variable(load, "enable_thinking", Json::Bool(false)),
            "auto" => load.chat_variables.retain(|(name, _)| name != "enable_thinking"),
            _ => return Err(invalid("--reasoning", value, "on, off or auto")),
        },
        "--reasoning-format" => {
            options.reasoning_format = ReasoningFormat::from_name(value)
                .ok_or_else(|| invalid("--reasoning-format", value, "none or auto"))?;
        }
        "--reasoning-effort" => {
            if value.is_empty() {
                return Err(invalid("--reasoning-effort", value, "a level, or default"));
            }
            if value == "default" {
                load.chat_variables.retain(|(name, _)| name != "reasoning_effort");
            } else {
                set_chat_variable(load, "reasoning_effort", Json::String(value.to_owned()));
            }
        }
        "--reasoning-preserve" => {
            let on = match value {
                "true" => true,
                "false" => false,
                _ => return Err(invalid("--reasoning-preserve", value, "true or false")),
            };
            set_chat_variable(load, "preserve_reasoning", Json::Bool(on));
        }
        other => defaults::set(&mut options.defaults, other, value)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--help-json` reads the table, so what it says must be true of every row: a kind the
    /// code knows for every option, and choices the option takes.
    #[test]
    fn every_option_has_a_kind_and_every_choice_is_one_the_option_takes() {
        let document: serde_json::Value = serde_json::from_str(&help_json()).unwrap();
        let options = document["options"].as_array().unwrap();
        assert_eq!(options.len(), OPTIONS.len());
        for opt in OPTIONS {
            let kind = opt.value_kind();
            assert!(
                ["switch", "number", "size", "list", "choice", "path", "text"].contains(&kind),
                "{}: {kind}",
                opt.flag
            );
            assert_eq!(opt.value.is_none(), kind == "switch", "{}", opt.flag);
            let choices = opt.choice_words();
            assert_eq!(!choices.is_empty(), kind == "choice", "{}", opt.flag);
            if opt.scope != Scope::Model {
                continue;
            }
            for word in &choices {
                let mut model = ModelOptions::default();
                set(&mut model, opt.flag, word)
                    .unwrap_or_else(|e| panic!("{} lists {word}, and refuses it: {e}", opt.flag));
            }
            if !choices.is_empty() {
                let mut model = ModelOptions::default();
                assert!(set(&mut model, opt.flag, "no-such-word").is_err(), "{}", opt.flag);
            }
        }
    }

    #[test]
    fn a_default_is_what_the_help_states_between_its_brackets() {
        let default = |flag: &str| find(flag).unwrap().0.stated_default();
        assert_eq!(default("--parallel"), Some("4"));
        assert_eq!(default("--reasoning-format"), Some("auto"));
        // A default that has brackets of its own.
        assert_eq!(default("--dry-sequence-breakers"), Some(r#"["\n", ":", "\"", "*"]"#));
        assert_eq!(default("--model"), None);
        // Every option that says "default" says it in the form the reader takes.
        for opt in OPTIONS.iter().filter(|opt| opt.help.contains("[default:")) {
            assert!(opt.stated_default().is_some_and(|text| !text.is_empty()), "{}", opt.flag);
        }
    }

    #[test]
    fn lora_options_take_files_scales_and_whether_to_apply_at_start() {
        let mut model = ModelOptions::default();
        assert!(model.load.loras.is_empty() && !model.load.lora_init_without_apply);
        set(&mut model, "--lora", "a.gguf").unwrap();
        assert_eq!(
            model.load.loras,
            vec![plan::LoraOption { path: PathBuf::from("a.gguf"), scale: 1.0 }]
        );
        set(&mut model, "--lora", "b.gguf, /models/c.gguf").unwrap();
        assert_eq!(
            model.load.loras,
            vec![
                plan::LoraOption { path: PathBuf::from("a.gguf"), scale: 1.0 },
                plan::LoraOption { path: PathBuf::from("b.gguf"), scale: 1.0 },
                plan::LoraOption { path: PathBuf::from("/models/c.gguf"), scale: 1.0 },
            ]
        );
        set(&mut model, "--lora-scaled", "d.gguf:0.5").unwrap();
        set(&mut model, "--lora-scaled", "e.gguf:2, f.gguf:-0.25").unwrap();
        assert_eq!(
            &model.load.loras[3..],
            &[
                plan::LoraOption { path: PathBuf::from("d.gguf"), scale: 0.5 },
                plan::LoraOption { path: PathBuf::from("e.gguf"), scale: 2.0 },
                plan::LoraOption { path: PathBuf::from("f.gguf"), scale: -0.25 },
            ]
        );
        // A path with a colon in it is not split at the first colon.
        set(&mut model, "--lora-scaled", "dir:name.gguf:0.75").unwrap();
        assert_eq!(
            model.load.loras.last().unwrap(),
            &plan::LoraOption { path: PathBuf::from("dir:name.gguf"), scale: 0.75 }
        );
        set(&mut model, "--lora-init-without-apply", "true").unwrap();
        assert!(model.load.lora_init_without_apply);
        set(&mut model, "--lora-init-without-apply", "false").unwrap();
        assert!(!model.load.lora_init_without_apply);

        for (flag, value, words) in [
            ("--lora", ",", "adapter files separated by commas"),
            ("--lora", "a.gguf,", "adapter files separated by commas"),
            ("--lora-scaled", "a.gguf", "FILE:SCALE"),
            ("--lora-scaled", ":1", "FILE:SCALE"),
            ("--lora-scaled", "a.gguf:", "FILE:SCALE"),
            ("--lora-scaled", "a.gguf:abc", "FILE:SCALE"),
            ("--lora-scaled", "a.gguf:inf", "FILE:SCALE"),
            ("--lora-scaled", "a.gguf:NaN", "FILE:SCALE"),
            ("--lora-init-without-apply", "yes", "true or false"),
        ] {
            let error = set(&mut ModelOptions::default(), flag, value).unwrap_err();
            assert_eq!(error.flag, flag, "{flag} {value}");
            assert!(error.expected.contains(words), "{flag} {value}: {}", error.expected);
        }
    }

    #[test]
    fn the_environment_names_what_the_file_names() {
        assert_eq!(variable_of("--top-p"), "ARES_TOP_P");
        let document: serde_json::Value = serde_json::from_str(&help_json()).unwrap();
        let options = document["options"].as_array().unwrap();
        for opt in options.iter().filter(|opt| opt["scope"] != "command") {
            let key = opt["key"].as_str().unwrap();
            assert_eq!(opt["flag"], format!("--{key}"));
            assert_eq!(opt["env"], format!("ARES_{}", key.replace('-', "_").to_uppercase()));
        }
    }

    /// A program that reads `ares` of `--help-json` learns its form from the help of
    /// `--version`, so the help gives both lines `build.rs` makes.
    #[test]
    fn the_help_of_version_gives_both_forms_of_the_line() {
        let help = OPTIONS.iter().find(|opt| opt.flag == "--version").unwrap().help;
        let release = crate::describe::build_info(Some("v<version>"), "<commit>", "<date>");
        let other = crate::describe::build_info(None, "<commit>", "<date>");
        for line in [release, other] {
            assert!(help.contains(&line), "{line} is not in: {help}");
        }
    }

    /// The list `--help-json` gives is the one the loader dispatches through, so a build that
    /// runs another architecture cannot leave it out.
    #[test]
    fn help_json_lists_the_loaders_architectures() {
        let document: serde_json::Value = serde_json::from_str(&help_json()).unwrap();
        let architectures: Vec<&str> = document["architectures"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap())
            .collect();
        assert_eq!(architectures, crate::load::architectures().collect::<Vec<_>>());
        for architecture in &architectures {
            assert!(crate::load::is_implemented(architecture), "{architecture}");
        }
    }

    /// The cells of a Markdown table row, with `\|` kept as a literal pipe.
    fn table_cells(line: &str) -> Vec<String> {
        let mut cells = Vec::new();
        let mut cell = String::new();
        let mut chars = line.trim().chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\\' && chars.peek() == Some(&'|') {
                chars.next();
                cell.push('|');
            } else if c == '|' {
                cells.push(cell.trim().to_owned());
                cell.clear();
            } else {
                cell.push(c);
            }
        }
        cells.push(cell.trim().to_owned());
        if cells.first().is_some_and(|cell| cell.is_empty()) {
            cells.remove(0);
        }
        if cells.last().is_some_and(|cell| cell.is_empty()) {
            cells.pop();
        }
        cells
    }

    /// The text between backticks in `cell`, in order.
    fn backticked(cell: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut rest = cell;
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            tokens.push(after[..close].trim().to_owned());
            rest = &after[close + 1..];
        }
        tokens
    }

    fn name_and_placeholder(token: &str) -> (&str, Option<&str>) {
        match token.find(char::is_whitespace) {
            Some(at) => (&token[..at], Some(token[at..].trim())),
            None => (token, None),
        }
    }

    /// One row of an `| Option | Meaning | ... |` table of `docs/user/options.md`.
    struct PageOption {
        line: usize,
        raw: String,
        meaning: String,
        default: String,
        flag: String,
        short: Option<String>,
        off: Option<String>,
        choices: Vec<String>,
    }

    fn page_option(line_number: usize, cells: &[String], raw: &str) -> PageOption {
        let first = cells[0].clone();
        let meaning = cells.get(1).cloned().unwrap_or_default();
        let default = cells.last().cloned().unwrap_or_default();
        let mut flag = None;
        let mut short = None;
        let mut off = None;
        let mut placeholder = None;
        for token in backticked(&first) {
            let (name, value) = name_and_placeholder(&token);
            if name.starts_with("--") {
                if flag.is_none() {
                    flag = Some(name.to_owned());
                    placeholder = value.map(str::to_owned);
                } else {
                    off = Some(name.to_owned());
                }
            } else if name.starts_with('-') {
                short = Some(name.to_owned());
            }
        }
        let mut choices = Vec::new();
        if let Some(value) = &placeholder {
            let inner = value.trim_start_matches('<').trim_end_matches('>');
            if inner.contains('|') {
                choices = inner.split('|').map(|word| word.trim().to_owned()).collect();
            }
        }
        PageOption {
            line: line_number,
            raw: raw.trim().to_owned(),
            meaning,
            default,
            flag: flag.expect("an option row's first cell names a long option"),
            short,
            off,
            choices,
        }
    }

    /// The choice words a page gives as `` `word`: ... `` in a row's Meaning cell,
    /// for options whose placeholder does not list them.
    fn choices_from_meaning(meaning: &str) -> Vec<String> {
        let mut found = Vec::new();
        let mut rest = meaning;
        while let Some(open) = rest.find('`') {
            let after = &rest[open + 1..];
            let Some(close) = after.find('`') else { break };
            let word = after[..close].trim();
            let tail = &after[close + 1..];
            if tail.starts_with(':') {
                found.push(word.to_owned());
            }
            rest = tail;
        }
        found
    }

    fn options_page() -> String {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/user/options.md");
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
    }

    /// A default is compared only where both sides give one plain value, not a
    /// sentence or a phrase.
    fn plain_value(text: &str) -> Option<&str> {
        let text = text.trim();
        let text = if text.len() >= 2 && text.starts_with('`') && text.ends_with('`') {
            &text[1..text.len() - 1]
        } else {
            text
        };
        (!text.is_empty() && !text.chars().any(char::is_whitespace)).then_some(text)
    }

    #[test]
    fn the_options_page_and_the_option_table_agree() {
        let text = options_page();
        let mut rows = Vec::new();
        let mut in_option_table = false;
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim_end_matches('\r');
            if !trimmed.trim_start().starts_with('|') {
                in_option_table = false;
                continue;
            }
            let cells = table_cells(trimmed);
            if cells.len() >= 2 && cells[0] == "Option" {
                in_option_table = true;
                continue;
            }
            if in_option_table && cells.len() >= 3 && cells[0].starts_with('`') {
                rows.push(page_option(index + 1, &cells, trimmed));
            }
        }
        let mut errors = Vec::new();
        let mismatch = |opt: &Opt, row: &PageOption, what: String| {
            format!(
                "{}: {what}\n  options.rs help: {}\n  options.md:{}: {}",
                opt.flag, opt.help, row.line, row.raw
            )
        };
        for row in &rows {
            let Some(opt) = OPTIONS.iter().find(|opt| opt.flag == row.flag) else {
                errors.push(format!(
                    "{}: in docs/user/options.md line {} but not in OPTIONS\n  options.md:{}: {}",
                    row.flag, row.line, row.line, row.raw
                ));
                continue;
            };
            if opt.short != row.short.as_deref() {
                errors.push(mismatch(
                    opt,
                    row,
                    format!(
                        "short form differs: OPTIONS has {:?}, page has {:?}",
                        opt.short, row.short
                    ),
                ));
            }
            if opt.off != row.off.as_deref() {
                errors.push(mismatch(
                    opt,
                    row,
                    format!(
                        "off spelling differs: OPTIONS has {:?}, page has {:?}",
                        opt.off, row.off
                    ),
                ));
            }
            let page_choices = if row.choices.is_empty() && !opt.choice_words().is_empty() {
                choices_from_meaning(&row.meaning)
            } else {
                row.choices.clone()
            };
            let option_choices = opt.choice_words();
            if !option_choices.is_empty() || !page_choices.is_empty() {
                let mut sorted_option: Vec<&str> = option_choices.clone();
                sorted_option.sort_unstable();
                let mut sorted_page = page_choices.clone();
                sorted_page.sort_unstable();
                if sorted_option != sorted_page {
                    errors.push(mismatch(
                        opt,
                        row,
                        format!(
                            "choices differ: OPTIONS has {:?}, page has {:?}",
                            option_choices, page_choices
                        ),
                    ));
                }
            }
            if let Some(help_default) = opt.stated_default()
                && let (Some(a), Some(b)) = (plain_value(help_default), plain_value(&row.default))
                && a != b
            {
                errors.push(mismatch(
                    opt,
                    row,
                    format!("default differs: OPTIONS has {a:?}, page has {b:?}"),
                ));
            }
            for cell in [&row.meaning, &row.default] {
                for token in backticked(cell) {
                    let name = token.split('=').next().unwrap_or(token.as_str());
                    if name.starts_with("ARES_")
                        && name.bytes().all(|byte| {
                            byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_'
                        })
                        && name != variable_of(opt.flag)
                    {
                        errors.push(mismatch(
                            opt,
                            row,
                            format!(
                                "environment variable differs: OPTIONS gives {}, page gives {name}",
                                variable_of(opt.flag)
                            ),
                        ));
                    }
                }
            }
        }
        for opt in OPTIONS {
            if !rows.iter().any(|row| row.flag == opt.flag) {
                errors.push(format!(
                    "{}: in OPTIONS but has no row in docs/user/options.md\n  options.rs help: {}",
                    opt.flag, opt.help
                ));
            }
        }
        // Every option spelling in a table is a real option, except the example of
        // how an option is written and the off spelling, which belongs to its option's row.
        let exceptions = ["--name", "--no-reasoning-preserve"];
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.starts_with('|') {
                continue;
            }
            let cells = table_cells(trimmed);
            let Some(first) = cells.first() else { continue };
            if !first.starts_with('`') {
                continue;
            }
            let Some(token) = backticked(first).into_iter().next() else { continue };
            let (name, _) = name_and_placeholder(&token);
            let flag = name.split('=').next().unwrap_or(name);
            if !flag.starts_with('-')
                || exceptions.contains(&flag)
                || OPTIONS
                    .iter()
                    .any(|opt| opt.flag == flag || opt.short == Some(flag) || opt.off == Some(flag))
            {
                continue;
            }
            let found = find(flag).is_some();
            if !found {
                errors.push(format!(
                    "{flag}: named in docs/user/options.md line {} but not an option\n  options.md:{}: {}",
                    index + 1,
                    index + 1,
                    trimmed
                ));
            }
        }
        // The environment examples give the variable of their option.
        let mut in_environment_table = false;
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if !trimmed.starts_with('|') {
                in_environment_table = false;
                continue;
            }
            let cells = table_cells(trimmed);
            if cells.len() >= 2 && cells[0] == "Command line" && cells[1] == "Environment" {
                in_environment_table = true;
                continue;
            }
            if !in_environment_table || cells.len() < 2 {
                continue;
            }
            let Some(command) = backticked(&cells[0]).into_iter().next() else { continue };
            let (flag, _) = name_and_placeholder(&command);
            let flag = flag.split('=').next().unwrap_or(flag);
            let Some((opt, _)) = find(flag) else {
                errors.push(format!(
                    "{flag}: in the environment table of docs/user/options.md line {} but not an option\n  options.md:{}: {}",
                    index + 1,
                    index + 1,
                    trimmed
                ));
                continue;
            };
            let Some(env) = backticked(&cells[1]).into_iter().next() else { continue };
            let env = env.split('=').next().unwrap_or(env.as_str());
            if env != variable_of(opt.flag) {
                errors.push(format!(
                    "{}: environment variable differs: OPTIONS gives {}, page gives {env}\n  options.rs help: {}\n  options.md:{}: {}",
                    opt.flag,
                    variable_of(opt.flag),
                    opt.help,
                    index + 1,
                    trimmed
                ));
            }
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }
}
