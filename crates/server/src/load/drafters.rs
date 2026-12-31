//! The drafters of a load: which file each of them is, the files that are written of it in four and
//! in two bits, which of those is kept, and which of the drafters draft.
//!
//! `--drafters` names a kind (`mtp`, `dflash`) or a file. A kind is the block of the model file, or
//! the model's official drafter, which [`fetch`] brings. Without the option a model may draft with
//! every drafter it has ([`wanted`]). Of every drafter two smaller files are written into the models
//! directory (`ares_model::drafters`).
//!
//! What is not decided yet is measured at the first load, all of it as one plan with one limit
//! ([`survey`]):
//!
//! - **the form of a drafter**: the smallest that surely drafts as well as the drafter as it is
//!   ([`Measured::is_as_good_as`](super::acceptance::Measured::is_as_good_as): by a margin beyond
//!   the spread of its chains). It is kept for the model file (`<model>-<kind>-<source>.choice`);
//! - **which of them draft**, where `--drafters` does not say it (#492): the MTP block, the DFlash
//!   drafter, both or none, by the speed of whole answers; and whether a mixture's DFlash drafter
//!   runs on a device the model does not use. A drafter takes VRAM that the experts' tiers or the
//!   context would have, and its windows read experts that may be in no tier, so it depends on the
//!   setup: the devices, `--vram`, `--ram`, the split, the context, the sequences and the formats
//!   of K and V. It is kept for that ([`KeptLineup`]: `<model>.<hash of the setup>.lineup`), and a load
//!   with another setup, or another build of Ares, measures once for it. What was named drafts.
//!
//! Every load after that takes what is kept without looking further.
//!
//! What a drafter decides is how many drafts are accepted, never what the model says. So a drafter
//! that cannot be had is no failure of a load: the model is loaded without it, and the log says so.
//! One that does not fit is loaded in a smaller form ([`survey::Bench::smaller`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_api::Engine;
use ares_core::units::Bytes;
use ares_gguf::{Gguf, Writer};
use ares_hub::dir::write_whole;
use ares_hub::{Dir, FetchError, Hub, Kept, Named, Single};
use ares_model::drafters::{About, Full, Kind, Level, Work, is_written};
use ares_model::files::fingerprint;

pub(crate) use self::survey::LIMIT;
use self::survey::{
    Asks, Bench, Chosen, Failed, Forms, Found, GaveWay, How, Lineup, Place, Verdict,
};
use super::acceptance::{self, Asked, Measured, Time, Within};
use super::{LoadError, Loaded, VRAM_HEADROOM, refuse};
use crate::models::{Drafting, LeftOut};
use crate::names;
use crate::plan::{DraftDevice, Drafter, LoadOptions, SplitKind};
use crate::say;

/// What the name of a file ends in that says which drafters draft with a setup ([`KeptLineup`]).
const LINEUP: &str = ".lineup";

/// The directory of the drafters in the models directory, and in it the one of their downloads.
const DRAFTERS: &str = "drafters";
const DOWNLOADS: &str = "drafters/download";

/// What a plan may take of each device of a load, read without opening one: ordinals and bytes
/// ([`super::vram::rooms`]).
pub(super) type Rooms = Vec<(u32, u64)>;

/// How much less room a device may show when a load has failed than when it began, and still count
/// as holding what the plan assumed: NVML's readings move by a few MiB as other programs draw.
const ROOM_NOISE: u64 = VRAM_HEADROOM / 8;

/// Whose a failed load or measurement with a drafter is (#302). Only the drafter's own is kept as a
/// verdict for the setup ([`Files::keep_held`]); anything else is tried again at the next load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Blame {
    /// The drafter's own: the plan's estimate does not fit it, or it fails on devices that held
    /// what the plan assumed, or whose room cannot be read.
    Drafter,
    /// Not the drafter's, and why: a device had less room when the load failed than the plan
    /// assumed when it began (other programs took it), or a measurement failed after it loaded.
    Other(String),
}

/// Whose the failure of a load with a drafter is: `before` and `after` are the rooms of its devices
/// when it began and when it had failed, where they can be read. Any error is the drafter's unless a
/// device lost room in between: the plan's estimate, its files, or a failure at set-up (a lack of
/// memory among them). Where the rooms cannot be read (no NVML, Vulkan) it is the drafter's too: a
/// failure of the moment is caught by the retry at the next start ([`RETRIED`]), and keeping nothing
/// would load every form again at every load.
fn blame_of(before: Option<&Rooms>, after: Option<&Rooms>) -> Blame {
    if let (Some(before), Some(after)) = (before, after) {
        for (ordinal, was) in before {
            let now = after.iter().find(|(at, _)| at == ordinal).map(|(_, room)| *room);
            if let Some(now) = now.filter(|now| now.saturating_add(ROOM_NOISE) < *was) {
                return Blame::Other(format!(
                    "device {ordinal} had {} of room when the load began and {} when it had \
                     failed: other programs took the memory the plan counted on",
                    Bytes(*was),
                    Bytes(now)
                ));
            }
        }
    }
    Blame::Drafter
}

/// The verdicts held for a setup that this process has tried again ([`Files::held`]): each is tried
/// once per server start, since what held a drafter out may have been the machine's at the time.
static RETRIED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// The lineups that were left out for want of room beside other models ([`Choosing`]): the first load
/// of the model alone tries them again, once per server start.
static BESIDE: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// The verdicts no file could be written for (a models directory that is read only), by the path of
/// the file: they hold while this process runs, so that not every load measures again.
static UNWRITTEN: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());

/// The verdict kept as `path`, in this process where no file could be written.
pub(super) fn read_kept(path: &Path) -> Option<String> {
    let unwritten = UNWRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    unwritten.get(path).cloned().or_else(|| fs::read_to_string(path).ok())
}

/// Keeps a verdict as `path`; where it cannot be written, in this process, and the error is said.
pub(super) fn write_kept(path: &Path, text: String) -> std::io::Result<()> {
    let parent = path.parent().map_or(Ok(()), fs::create_dir_all);
    let written = parent.and_then(|()| write_whole(path, text.as_bytes()));
    let mut unwritten = UNWRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    match &written {
        Ok(()) => unwritten.remove(path),
        Err(_) => unwritten.insert(path.to_owned(), text),
    };
    written
}

/// The downloads of drafters nobody named that failed, and why: each is tried once by a process, so
/// that a machine without the network does not wait for it at every load.
static UNFETCHED: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());

/// Why the download at `path` is not tried again by this process ([`UNFETCHED`]).
fn unfetched(path: &Path) -> Option<String> {
    UNFETCHED.lock().unwrap_or_else(|e| e.into_inner()).get(path).cloned()
}

/// The most the download of a drafter nobody named may hold up a load.
const FETCH_LIMIT: Duration = Duration::from_secs(300);

/// What was chosen of the drafters of the models directory `dir` since `since`, a line each:
/// `mtp: q4 kept (Q4: 1.13 drafts of three are right, ...)`, and which of them draft.
pub(crate) fn chosen_since(dir: &Dir, since: std::time::SystemTime) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir.root().join(DRAFTERS)) else { return Vec::new() };
    let mut lines = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let stem = name.strip_suffix(".choice");
        if stem.is_none() && !name.ends_with(LINEUP) {
            continue;
        }
        let fresh = entry.metadata().and_then(|found| found.modified()).is_ok_and(|at| at >= since);
        let Ok(text) = fs::read_to_string(entry.path()) else { continue };
        if !fresh {
            continue;
        }
        let Some(stem) = stem else {
            if let Some(kept) = KeptLineup::read(&text) {
                // The speeds, without how they compare.
                let speed = |part: &&str| part.contains(" tok/s");
                let speeds = super::join(kept.why.split("; ").filter(speed), "; ");
                lines.push(format!("{}: what drafts on this machine ({speeds})", kept.lineup));
            }
            continue;
        };
        // `<model>-<kind>-<source>`, and the choice, the encoder and what was measured.
        let kind = stem.split('-').nth(1).unwrap_or("drafter");
        let mut said = text.lines();
        let (choice, why) = (said.next().unwrap_or_default(), said.nth(1).unwrap_or_default());
        let choice = if choice == "file" { "the drafter as it is" } else { choice };
        lines.push(format!("{kind}: {choice} kept ({why})"));
    }
    lines.sort();
    lines
}

/// What a loader does about a drafter that was not chosen yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    /// It is written smaller and chosen: the server's loader.
    Decide,
    /// One that was chosen is used, any other as it is, and nothing is written.
    #[default]
    UseKept,
}

/// A drafter that takes part in a load.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Wanted {
    kind: Kind,
    origin: Origin,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Origin {
    /// Among the tensors of the model file.
    InModel,
    /// A file the operator named.
    File(PathBuf),
    /// The model's official one, which is fetched.
    Official(&'static Single),
}

impl Wanted {
    /// The drafter as the model's loader takes it when it is used as it is.
    fn as_it_is(&self) -> Option<Drafter> {
        match &self.origin {
            Origin::InModel => Some(Drafter::Mtp),
            Origin::File(path) => Some(Drafter::File(path.clone())),
            Origin::Official(_) => None,
        }
    }

    /// What it is, for the log.
    fn title(&self) -> String {
        match &self.origin {
            Origin::InModel => "the model file's MTP block".to_owned(),
            Origin::File(path) => path.display().to_string(),
            Origin::Official(single) => {
                format!("{} of {}", single.file.path, single.source.repository)
            }
        }
    }
}

/// The table's model of the same norms as the file `gguf`.
fn family(gguf: &Gguf) -> Option<&'static Named> {
    let data = |name: &str| gguf.tensor(name).map(|tensor| gguf.data(tensor));
    ares_hub::table::family(gguf.architecture()?, &data)
}

/// The table's model of a load: the one named by `--model`, else the one whose family the file
/// `gguf` matches.
fn named_of(options: &LoadOptions, gguf: &Gguf) -> Option<&'static Named> {
    options.named.or_else(|| family(gguf).filter(|_| !gguf.is_hollow()))
}

/// What the log says where the MTP block that drafts (`wanted`, the model file's own or a file
/// named) is one the model's makers have since replaced (`Named::older_mtp`): the quants of Qwen4
/// 35B-A3B fetched before unsloth's block of 2026-12-07 (revision 85a51187, which Ares's table
/// takes too) carry the older one. Nothing is swapped: the block drafts as it is, and the line
/// names the remedies.
fn older_block(options: &LoadOptions, gguf: &Gguf, wanted: &Wanted) -> Option<String> {
    if wanted.kind != Kind::Mtp || gguf.is_hollow() {
        return None;
    }
    let named = named_of(options, gguf)?;
    let named_file;
    let file = match &wanted.origin {
        Origin::InModel => gguf,
        Origin::File(path) => {
            named_file = Gguf::open(path).ok()?;
            &named_file
        }
        Origin::Official(_) => return None,
    };
    let data = |name: &str| file.tensor(name).map(|tensor| file.data(tensor));
    if !named.carries_older_block(&data) {
        return None;
    }
    Some(older_said(named, &wanted.title(), options.named.is_some(), false))
}

/// The model whose file carries an older MTP block than the table's
/// (`Named::carries_older_block`), whether loaded by name or by a file of its family, where its
/// block would draft by default: the model then drafts with none unless `--drafters` asks, since
/// the older block was measured slower than none where the new one pays. A header alone says
/// nothing of its block.
fn older_by_default(options: &LoadOptions, gguf: &Gguf) -> Option<&'static Named> {
    let named = named_of(options, gguf)?;
    if !named.mtp_by_default || options.drafters.is_some() || gguf.is_hollow() {
        return None;
    }
    Full::mtp(gguf)?;
    let data = |name: &str| gguf.tensor(name).map(|tensor| gguf.data(tensor));
    named.carries_older_block(&data).then_some(named)
}

/// The line of [`older_block`] for the block `title` of the model `named`, loaded by name or not;
/// `by_default`: the block would have drafted by default and the model drafts with none
/// ([`older_by_default`]).
fn older_said(named: &Named, title: &str, by_name: bool, by_default: bool) -> String {
    let Some(new) = &named.mtp else {
        return format!("drafter mtp: {title} is an older MTP block of {}.", named.title);
    };
    let repository = new.source.repository;
    let revision = new.source.revision.get(..8).unwrap_or(new.source.revision);
    let drafts = if by_default {
        "so the model drafts with none by default (--drafters mtp drafts with it)"
    } else {
        "it drafts as it is"
    };
    let said = format!(
        "drafter mtp: {title} is an older MTP block of {} than the one {repository} has published \
         since (revision {revision}), which gets more drafts right; {drafts}. To draft with the new \
         block,",
        named.title,
    );
    let file = new.file.path;
    if by_name {
        format!(
            "{said} move the model file away, and a load by name fetches the quant at that \
             revision; or fetch the block's file ({file} of {repository} at {revision}) and name \
             it with --drafters FILE"
        )
    } else {
        format!(
            "{said} update the model file with {repository}'s MTP/graft_mtp.py, fetch it again at \
             that revision or later, or name the new block's file ({file}) with --drafters"
        )
    }
}

/// The drafters `options` ask for with the model of `gguf`, which may be a header alone. A file that
/// is no drafter at all is left to the load, which says what it is: it is in the second list.
fn wanted(options: &LoadOptions, gguf: &Gguf) -> Result<(Vec<Wanted>, Vec<Drafter>), LoadError> {
    // A model the table knows drafts with its MTP block by default where the table says so, by
    // name or by a file of its family; a file the table does not know drafts with the block it
    // carries. An older block is left out unless `--drafters` names it. The official DFlash
    // drafter drafts by default too, where the table has one, but for a mixture under a layer
    // split, for which it is not built. Which of them do is measured where there is a choice
    // ([`survey`]).
    let block = Full::mtp(gguf).is_some();
    let named = named_of(options, gguf);
    let wants_block = named.map_or(block, |named| named.mtp_by_default);
    let wants_dflash = named.is_some_and(|n| n.dflash.is_some())
        && !(mixture(gguf) && options.split == Some(SplitKind::Layer));
    let list = match &options.drafters {
        Some(list) => list.clone(),
        None => {
            // A device named for the DFlash drafter is for it alone.
            let own = matches!(options.draft_device, Some(DraftDevice::Own(..))) && wants_dflash;
            let mtp = wants_block && !own && older_by_default(options, gguf).is_none();
            let mtp = mtp.then_some(Drafter::Mtp);
            mtp.into_iter().chain(wants_dflash.then_some(Drafter::Dflash)).collect()
        }
    };
    let official = |kind: Kind| {
        let Some(named) = named else {
            return Err(refuse(match kind {
                Kind::Mtp => {
                    "--drafters mtp: this model file carries no MTP block, and Ares knows no \
                     official one of this model; a file of the block is named by its path"
                }
                Kind::Dflash => {
                    "--drafters dflash: Ares knows no official DFlash drafter of this model; a file \
                     of one is named by its path"
                }
            }));
        };
        Ok(Origin::Official(match kind {
            Kind::Mtp => named.mtp.as_ref().ok_or_else(|| {
                refuse(match &named.dflash {
                    Some(_) => format!(
                        "--drafters mtp: {} has no MTP block; --drafters dflash drafts with its \
                         DFlash drafter",
                        named.title
                    ),
                    None => format!(
                        "--drafters mtp: {} has no MTP block; a file of one is named by its path",
                        named.title
                    ),
                })
            })?,
            Kind::Dflash => named.dflash.as_ref().ok_or_else(|| {
                refuse(format!(
                    "--drafters dflash: there is no DFlash drafter of {} yet; a file of one is \
                     named by its path",
                    named.title
                ))
            })?,
        }))
    };
    // One of a kind, whichever way it is named, before anything else is said of them.
    let mut kinds = Vec::new();
    for drafter in &list {
        kinds.push(match drafter {
            Drafter::Mtp => Some(Kind::Mtp),
            Drafter::Dflash => Some(Kind::Dflash),
            Drafter::File(path) => {
                let file = Gguf::open(path)
                    .map_err(|e| refuse(format!("--drafters {}: {e}", path.display())))?;
                Full::of(&file).map(|full| full.kind())
            }
        });
    }
    let of = |kind: Kind| kinds.iter().filter(|found| **found == Some(kind)).count();
    if of(Kind::Mtp) > 1 && list.contains(&Drafter::Mtp) {
        return Err(refuse(
            "--drafters: mtp names the MTP block of the model and a file names another; the model \
             drafts with one",
        ));
    }
    if of(Kind::Mtp) > 1 || of(Kind::Dflash) > 1 {
        return Err(refuse("--drafters: one MTP block and one DFlash drafter at most"));
    }
    let (mut found, mut others) = (Vec::new(), Vec::new());
    for (drafter, kind) in list.into_iter().zip(kinds) {
        let Some(kind) = kind else {
            others.push(drafter);
            continue;
        };
        let origin = match drafter {
            Drafter::Mtp if block => Origin::InModel,
            Drafter::Mtp | Drafter::Dflash => official(kind)?,
            Drafter::File(path) => Origin::File(path),
        };
        found.push(Wanted { kind, origin });
    }
    Ok((found, others))
}

/// Refuses what `options` ask of the model of `gguf` (which may be a header alone) that no load would
/// do, before a byte of a drafter is fetched.
pub(super) fn check(gguf: &Gguf, options: &LoadOptions) -> Result<(), LoadError> {
    let (found, others) = wanted(options, gguf)?;
    let official = |wanted: &&Wanted| matches!(wanted.origin, Origin::Official(_));
    let there = found.iter().filter_map(Wanted::as_it_is).chain(others).collect();
    let promised = found.iter().any(|wanted| official(&wanted));
    // The load's check below reads only the drafters that are there, and lets a promised one
    // stand for the one it fetches: what `--draft-device` asks of an official drafter is said
    // here, as the load would say it once the drafter is there.
    if mixture(gguf) && promised && options.draft_device.is_some() {
        let promised_mtp = found.iter().filter(official).any(|wanted| wanted.kind == Kind::Mtp);
        if matches!(options.draft_device, Some(DraftDevice::Own(..))) && promised_mtp {
            return Err(refuse(super::mixture::MTP_AWAY));
        }
        if !found.iter().any(|wanted| wanted.kind == Kind::Dflash) {
            return Err(refuse(super::mixture::NO_DFLASH));
        }
    }
    super::outlook::check(gguf, &with(options, there), promised)
}

/// `options` with the drafters `list`.
fn with(options: &LoadOptions, list: Vec<Drafter>) -> LoadOptions {
    LoadOptions { drafters: Some(list), ..options.clone() }
}

/// Where the files written of one drafter for one model file are, and what they say of themselves.
#[derive(Debug, Clone)]
struct Files {
    dir: PathBuf,
    stem: String,
    kind: Kind,
    about: About,
    /// The setup of the load ([`setup`]), by which what loaded without a decision is kept.
    setup: String,
}

/// A hash of the text of a setup (FNV-1a), which names the files kept for it: loads with other
/// devices or options keep theirs.
pub(super) fn hash_of(setup: &str) -> String {
    let hash = setup
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    format!("{hash:016x}")
}

/// How often a decision is tried that the time was not enough for, or that stayed open: at the
/// first loads of so many starts of the server.
const TRIES: u32 = 2;

/// What loaded without a decision with a setup ([`Files::held`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Held {
    choice: Choice,
    /// The loads whose time was over before it was decided.
    late: Option<u32>,
}

/// What was kept of a drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Choice {
    AsItIs,
    Level(Level),
    /// No form of it loaded at the first load with a setup, and the model loaded without it: it is
    /// left out with that setup. Only ever kept by setup ([`Files::keep_held`]).
    Without,
}

impl Choice {
    fn name(self) -> &'static str {
        match self {
            Choice::AsItIs => "file",
            Choice::Level(level) => level.name(),
            Choice::Without => "none",
        }
    }

    /// Its name in the log.
    fn title(self) -> &'static str {
        match self {
            Choice::AsItIs => "the drafter as it is",
            Choice::Level(Level::Q4) => "Q4",
            Choice::Level(Level::Q2) => "Q2",
            Choice::Without => "the model without it",
        }
    }

    fn of(name: &str) -> Option<Self> {
        let all =
            [Choice::AsItIs, Choice::Level(Level::Q4), Choice::Level(Level::Q2), Choice::Without];
        all.into_iter().find(|choice| choice.name() == name)
    }
}

impl Files {
    fn of(
        dir: &Dir,
        gguf: &Gguf,
        wanted: &Wanted,
        options: &LoadOptions,
    ) -> Result<Self, LoadError> {
        let model = fingerprint(gguf);
        let source = match &wanted.origin {
            Origin::Official(single) => single.file.short().to_owned(),
            // The block itself: a file whose block was replaced keeps its fingerprint, which
            // samples the whole file, and what was written and measured of the older block is
            // not the new one's.
            Origin::InModel => match Full::mtp(gguf).filter(|_| !gguf.is_hollow()) {
                Some(block) => block.digest(12),
                None => model[..12].to_owned(),
            },
            Origin::File(path) => {
                let file = Gguf::open(path)
                    .map_err(|e| refuse(format!("--drafters {}: {e}", path.display())))?;
                let mut source = fingerprint(&file)[..12].to_owned();
                // A drafter that reads the attention input reads what its 35B files were
                // trained on; the forms and verdicts kept for it before that change were
                // measured with the mean of the streams. A source of another name measures
                // them again, and leaves the other drafters' names as they are.
                if wanted.kind == Kind::Dflash
                    && let Ok(config) = ares_model::dflash::Config::from_gguf(&file)
                    && let Some(shape) = ares_model::architectures::of(gguf)
                        .and_then(|architecture| (architecture.shape)(gguf).ok())
                    && config
                        .tap_for(&shape)
                        .is_ok_and(|choice| choice.tap == ares_model::dflash::Tap::AttentionInput)
                {
                    source.push_str("-attn-input");
                }
                source
            }
        };
        Ok(Self {
            dir: dir.root().join(DRAFTERS),
            stem: format!("{model}-{}-{source}", wanted.kind.name()),
            kind: wanted.kind,
            about: About { model, source },
            setup: setup(options, gguf),
        })
    }

    fn level(&self, level: Level) -> PathBuf {
        self.dir.join(format!("{}-{}.gguf", self.stem, level.name()))
    }

    fn choice(&self) -> PathBuf {
        self.dir.join(format!("{}.choice", self.stem))
    }

    /// Where what loaded without a decision is kept for the setup of this load: it says nothing of
    /// another context, other devices or other limits, which decide for themselves.
    fn held_file(&self) -> PathBuf {
        self.dir.join(format!("{}.{}.held", self.stem, hash_of(&self.setup)))
    }

    /// What loaded without a decision with the setup of this load, by the encoders of this build,
    /// where it is there.
    fn held(&self) -> Option<Held> {
        let text = read_kept(&self.held_file())?;
        let mut lines = text.lines();
        let choice = Choice::of(lines.next()?.trim())?;
        let ours = lines.next()? == format!("setup {}", self.setup)
            && lines.next()? == format!("encoder {}", self.kind.encoder());
        let there = match choice {
            Choice::Level(level) => self.has(level),
            Choice::AsItIs | Choice::Without => true,
        };
        let late = lines.next().and_then(|line| line.strip_prefix("late ")?.parse().ok());
        (ours && there).then_some(Held { choice, late })
    }

    /// Keeps `choice` for the setup of this load alone, with why nothing was decided; `late` counts
    /// the loads whose time was over before it was. Nothing is removed: another setup may decide,
    /// and a download is not fetched again. Kept now, it counts as tried in this process: the next
    /// server start tries it again, one that was late only so often ([`TRIES`]).
    fn keep_held(&self, choice: Choice, late: Option<u32>, why: &str) -> std::io::Result<()> {
        let late = late.map(|tries| format!("late {tries}\n")).unwrap_or_default();
        let text = format!(
            "{}\nsetup {}\nencoder {}\n{late}{why}\n",
            choice.name(),
            self.setup,
            self.kind.encoder()
        );
        let written = write_kept(&self.held_file(), text);
        self.mark_retried();
        written
    }

    /// Whether this process has tried the verdict held for this setup again ([`RETRIED`]).
    fn retried(&self) -> bool {
        RETRIED.lock().unwrap_or_else(|e| e.into_inner()).contains(&self.held_file())
    }

    /// Notes that this process has tried the verdict held for this setup again.
    fn mark_retried(&self) {
        RETRIED.lock().unwrap_or_else(|e| e.into_inner()).insert(self.held_file());
    }

    /// Removes the verdict held for this setup: the drafter loaded when it was tried again.
    fn drop_held(&self) {
        let path = self.held_file();
        UNWRITTEN.lock().unwrap_or_else(|e| e.into_inner()).remove(&path);
        match fs::remove_file(&path) {
            Ok(()) => tracing::info!(
                "the drafter loads with these devices and options now: {} is removed",
                path.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!("{}: {error}", path.display()),
        }
    }

    /// The bytes of the file that was written of `form`.
    fn size(&self, form: Choice) -> Option<u64> {
        let Choice::Level(level) = form else { return None };
        fs::metadata(self.level(level)).ok().map(|file| file.len())
    }

    /// `form` as the log says it, with its size where a file was written of it.
    fn said(&self, form: Choice) -> String {
        match self.size(form) {
            Some(bytes) => format!("{} ({})", form.title(), Bytes(bytes)),
            None => form.title().to_owned(),
        }
    }

    /// Whether the file of `level` is there, as this build writes it.
    fn has(&self, level: Level) -> bool {
        Gguf::open(self.level(level))
            .is_ok_and(|file| is_written(&file, self.kind, level, &self.about))
    }

    /// What was chosen by the encoders of this build. Its file may be gone: made again it is the same.
    fn chosen(&self) -> Option<Choice> {
        let text = read_kept(&self.choice())?;
        let encoder = format!("encoder {}", self.kind.encoder());
        let choice = Choice::of(text.lines().next()?.trim())?;
        text.lines().any(|line| line == encoder).then_some(choice)
    }

    /// What was chosen, where it is there.
    fn kept(&self) -> Option<Choice> {
        self.chosen().filter(|choice| match choice {
            Choice::AsItIs => true,
            Choice::Level(level) => self.has(*level),
            // Only ever kept by setup.
            Choice::Without => false,
        })
    }

    /// The levels of `full` that are written: the chosen one, and while nothing is chosen all that are
    /// worth a file.
    fn levels(&self, full: &Full<'_>, download: bool) -> Vec<Level> {
        match self.chosen() {
            Some(Choice::Level(level)) => vec![level],
            _ => worth(full, download),
        }
    }

    /// Keeps `choice` with what it was made by, and removes what it was chosen from.
    fn keep(&self, choice: Choice, why: &str) -> std::io::Result<()> {
        let text = format!("{}\nencoder {}\n{why}\n", choice.name(), self.kind.encoder());
        write_kept(&self.choice(), text)?;
        for level in Level::ALL {
            if choice != Choice::Level(level) {
                match fs::remove_file(self.level(level)) {
                    Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                        return Err(error);
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// What a load does about one drafter.
#[derive(Debug, Clone, PartialEq)]
enum State {
    /// This form is the one, and nothing is to be chosen.
    Settled(Choice),
    /// One of these is chosen, of which the first is what the others are held against.
    Open(Vec<Choice>),
    /// It is not there, and why.
    Missing(String),
}

/// The levels of `full` that are worth a file: each smaller by a tenth than what is there before it.
/// Q4 of an official drafter always is (`download`): the download is not kept.
fn worth(full: &Full<'_>, download: bool) -> Vec<Level> {
    let mut levels = Vec::new();
    let mut before = full.bytes();
    for level in Level::ALL {
        let bytes = full.bytes_at(level);
        if (download && level == Level::Q4) || bytes.saturating_mul(10) <= before.saturating_mul(9)
        {
            levels.push(level);
            before = bytes;
        }
    }
    levels
}

/// Where a drafter that is there without a download is.
fn open_source(wanted: &Wanted, gguf: &Gguf) -> Result<Gguf, LoadError> {
    match &wanted.origin {
        Origin::File(path) => Ok(Gguf::open(path)?),
        _ => Ok(gguf.reopen()?),
    }
}

/// The threads that write a drafter, at the lowest priority (`quiet`) while a model may be served.
fn work(stop: &AtomicBool, quiet: bool) -> Work<'_> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    Work { threads, begins: if quiet { &lowest_priority } else { &|| {} }, stop }
}

/// Puts the calling thread behind everything else that runs.
fn lowest_priority() {
    // SAFETY: the call reads its three numbers; 0 is the calling thread.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
}

/// Writes the `levels` of `full` that are not there.
fn make(
    full: &Full<'_>,
    files: &Files,
    levels: &[Level],
    title: &str,
    work: Work<'_>,
) -> Result<(), String> {
    fs::create_dir_all(&files.dir).map_err(|e| format!("{}: {e}", files.dir.display()))?;
    Writer::sweep(&files.dir);
    for level in levels.iter().filter(|level| !files.has(**level)) {
        crate::progress::doing(format!(
            "writing a smaller copy of the drafter ({})",
            level.name().to_uppercase()
        ));
        say!(
            "Drafter   writes a smaller copy of the {} drafter, {}, once",
            full.kind().name(),
            level.name().to_uppercase()
        );
        let path = files.level(*level);
        let written = full
            .write(*level, &files.about, &path, work)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        tracing::info!(
            "drafter {}: {title} ({}) is written in {} of {} as {} in {:.1} s; its values are off by \
             {:.1} %",
            full.kind().name(),
            Bytes(full.bytes()),
            level.name().to_uppercase(),
            Bytes(written.bytes),
            path.display(),
            written.seconds,
            100.0 * written.error,
        );
    }
    Ok(())
}

/// What is done about `wanted` in a load of the model of `gguf`, whose files are `files` (or why
/// there is no directory for them, which refuses only a drafter that was `named`). With [`Mode::Decide`] what is to be chosen from is written, where
/// it is not there, and a verdict held for this setup is tried again once per server start (`true`
/// with the state).
fn state(
    gguf: &Gguf,
    wanted: &Wanted,
    files: Result<&Files, &str>,
    dir: Option<&Dir>,
    mode: Mode,
    named: bool,
    stop: &AtomicBool,
) -> Result<(State, bool), LoadError> {
    let there = wanted.as_it_is().is_some();
    let as_it_is = State::Settled(Choice::AsItIs);
    let (files, dir) = match (files, dir) {
        (Ok(files), Some(dir)) => (files, dir),
        (files, _) => {
            let why = files.err().unwrap_or("there is no models directory");
            if !there && named {
                return Err(refuse(why));
            }
            if !there {
                return Ok((State::Missing(why.to_owned()), false));
            }
            if mode == Mode::Decide {
                let kind = wanted.kind.name();
                tracing::warn!("drafter {kind}: it is used as it is: {why}");
            }
            return Ok((as_it_is, false));
        }
    };
    // What loaded without a decision with this setup, else what was decided. The first is tried
    // again at the first load after the server starts: what held it may have been the machine's
    // (#302).
    let held = files.held();
    let again = held.is_some_and(|held| held.late.is_none_or(|tries| tries < TRIES))
        && mode == Mode::Decide
        && !files.retried();
    let held = held.map(|held| held.choice);
    if again {
        tracing::info!(
            "drafter {}: the verdict \"{}\" held for these devices and options is tried again, once \
             per server start ({})",
            wanted.kind.name(),
            held.map_or("", Choice::name),
            files.held_file().display()
        );
    }
    match held.filter(|_| !again).or_else(|| files.kept()) {
        Some(Choice::Without) => {
            let why = format!(
                "no form of it loaded with these devices and options, and the model did without \
                 it ({}; the first load after the server starts tries it again, and so does a \
                 load after that file is deleted)",
                files.held_file().display()
            );
            return Ok((State::Missing(why), again));
        }
        Some(choice) if there || choice != Choice::AsItIs => {
            return Ok((State::Settled(choice), again));
        }
        _ => {}
    }
    let Origin::Official(single) = &wanted.origin else {
        if mode == Mode::UseKept {
            return Ok((as_it_is, again));
        }
        let source = open_source(wanted, gguf)?;
        let Some(full) = Full::of(&source) else { return Ok((as_it_is, again)) };
        let levels = files.levels(&full, false);
        if levels.is_empty() {
            return Ok((as_it_is, again));
        }
        let missing = levels.iter().filter(|level| !files.has(**level));
        let need = missing.map(|level| full.bytes_at(*level)).sum();
        let made = ares_hub::fetch::has_room(dir, need)
            .map_err(|e| e.to_string())
            .and_then(|()| make(&full, files, &levels, &wanted.title(), work(stop, false)));
        if let Err(why) = made {
            tracing::warn!(
                "drafter {}: it is used as it is, since no smaller file of it is kept: {why}",
                wanted.kind.name()
            );
            return Ok((as_it_is, again));
        }
        if let Some(choice) = files.kept() {
            return Ok((State::Settled(choice), again));
        }
        let smaller = levels.iter().rev().map(|level| Choice::Level(*level));
        let forms = std::iter::once(Choice::AsItIs).chain(smaller).collect();
        return Ok((State::Open(forms), again));
    };
    // Q4 is to a download what the drafter as it is is to one that was there.
    let (q4, q2) = (Choice::Level(Level::Q4), Choice::Level(Level::Q2));
    if files.has(Level::Q4) {
        let state = match mode == Mode::Decide && files.has(Level::Q2) {
            true => State::Open(vec![q4, q2]),
            false => State::Settled(q4),
        };
        return Ok((state, again));
    }
    let place = dir.below(DOWNLOADS).path(&single.source, &single.file);
    if let Some(failed) = unfetched(&place).filter(|_| !named) {
        let why = format!(
            "{} is not there, and the server tries again to fetch it at its next start, or for a \
             load with --drafters {}: {failed}",
            wanted.title(),
            wanted.kind.name()
        );
        return Ok((State::Missing(why), again));
    }
    let why = format!(
        "{} is not there. Without the network, place the file by hand as {}",
        wanted.title(),
        place.display()
    );
    Ok((State::Missing(why), again))
}

/// The drafters of `options` (a model whose files are there) that are fetched, with their files,
/// where nothing of them is kept.
fn to_fetch(
    dir: &Dir,
    options: &LoadOptions,
    gguf: &Gguf,
) -> Result<Vec<(Wanted, &'static Single, Files)>, LoadError> {
    let mut missing = Vec::new();
    let found = wanted(options, gguf)?.0;
    // A drafter that was measured not to draft with this setup is not fetched again for it.
    let kept = match found.len() {
        0 => None,
        _ => Choosing::of(options, gguf, &found, dir)?.kept(Mode::Decide),
    };
    for wanted in found {
        let Origin::Official(single) = wanted.origin else { continue };
        if kept.as_ref().is_some_and(|kept| !kept.takes_part(wanted.kind)) {
            continue;
        }
        let files = Files::of(dir, gguf, &wanted, options)?;
        let there = files.has(Level::Q4) && files.has(Level::Q2);
        if files.kept().is_none_or(|choice| choice == Choice::AsItIs) && !there {
            missing.push((wanted, single, files));
        }
    }
    Ok(missing)
}

/// [`to_fetch`], without those nobody named whose download has failed in this process.
fn to_fetch_now(
    dir: &Dir,
    options: &LoadOptions,
    gguf: &Gguf,
) -> Result<Vec<(Wanted, &'static Single, Files)>, LoadError> {
    let mut missing = to_fetch(dir, options, gguf)?;
    if options.drafters.is_none() {
        let downloads = dir.below(DOWNLOADS);
        missing.retain(|(_, single, _)| {
            unfetched(&downloads.path(&single.source, &single.file)).is_none()
        });
    }
    Ok(missing)
}

/// What of the drafters of `options` is still to be fetched, in words; `None` where nothing is, and
/// where that cannot be said (which the load then does). Looks at the disk alone.
pub(super) fn missing(options: &LoadOptions) -> Option<String> {
    let options = names::resolve(options).ok()?;
    let gguf = options.open_model().ok()?;
    let missing = to_fetch_now(&names::dir(&options).ok()?, &options, &gguf).ok()?;
    let (wanted, single, _) = missing.first()?;
    Some(format!("the drafter {} ({})", wanted.title(), Bytes(single.file.bytes)))
}

/// The downloads of the drafters of `options` that are still to be fetched, each with the directory
/// its file goes to while it is fetched: what `ares setup` watches to show their progress. Empty
/// where nothing is to be fetched, and where the model's own file is not there to say it.
pub(crate) fn downloading(options: &LoadOptions) -> Vec<(&'static Single, Dir)> {
    let Ok(options) = names::resolve(options) else { return Vec::new() };
    let (Ok(gguf), Ok(dir)) = (options.open_model(), names::dir(&options)) else {
        return Vec::new();
    };
    let missing = to_fetch(&dir, &options, &gguf).unwrap_or_default();
    missing.into_iter().map(|(_, single, _)| (single, dir.below(DOWNLOADS))).collect()
}

/// Fetches the drafters of `options` (a model whose files are there) that are not there, writes them
/// in four and in two bits and removes what was fetched. One that cannot be had is no failure, and
/// the log says why; only one that was named and that the drive has no room for is.
///
/// A drafter nobody named does not hold up the model: it is tried once by a process, for some seconds
/// where there is no network and for [`FETCH_LIMIT`] at the most where it is slow; what came of it
/// stays. `patient`: whoever asks waits for it as for one that is named (`ares setup`).
pub(super) fn fetch(
    hub: &Hub,
    options: &LoadOptions,
    patient: bool,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    if options.drafters.as_ref().is_some_and(Vec::is_empty) {
        return Ok(());
    }
    let gguf = super::open(options)?;
    let official = |wanted: &Wanted| matches!(wanted.origin, Origin::Official(_));
    if !wanted(options, &gguf)?.0.iter().any(official) {
        return Ok(());
    }
    match names::dir(options) {
        Ok(dir) => fetch_into(hub, &dir, options, &gguf, patient, stop),
        // The model loads without it, and says why ([`state`]).
        Err(_) if options.drafters.is_none() => Ok(()),
        Err(error) => Err(error),
    }
}

fn fetch_into(
    hub: &Hub,
    dir: &Dir,
    options: &LoadOptions,
    gguf: &Gguf,
    patient: bool,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    let missing = match patient {
        true => to_fetch(dir, options, gguf)?,
        false => to_fetch_now(dir, options, gguf)?,
    };
    if missing.is_empty() {
        return Ok(());
    }
    check(gguf, options)?;
    // Optional: without the network the model loads without it, and is not held back by a part
    // an earlier start left.
    let unasked = options.drafters.is_none() && !patient;
    let hub = if unasked { hub.unasked(FETCH_LIMIT) } else { hub.optional() };
    let block = Full::mtp(gguf).is_some();
    // What is measured with it is said once it is there: without the network nothing is.
    say!(
        "Download  {} once, for a drafter: a small helper that makes replies faster{}",
        Bytes(missing.iter().map(|(_, single, _)| single.file.bytes).sum()),
        if unasked { "; --drafters none starts without one" } else { "" }
    );
    for (wanted, single, files) in missing {
        let skip = match wanted.kind {
            Kind::Dflash if block => "--drafters mtp or none loads without it",
            _ => "--drafters none loads without it",
        };
        let skip = match unasked {
            true => format!(
                "; it is given up where it would take longer than {} minutes, and {skip}",
                FETCH_LIMIT.as_secs() / 60
            ),
            false => String::new(),
        };
        match get(&hub, dir, &wanted, single, &files, &skip, stop) {
            Ok(()) => {}
            // A drafter nobody named is no reason to refuse the model.
            Err(Unfetched::NoRoom(why)) if options.drafters.is_none() => {
                tracing::warn!("drafter {}: it is not fetched: {why}", wanted.kind.name());
            }
            Err(Unfetched::NoRoom(why)) => {
                return Err(refuse(format!(
                    "--drafters {}: {why}; --drafters none loads the model without one",
                    wanted.kind.name()
                )));
            }
            // The server stops, and nothing is loaded without it either.
            Err(Unfetched::Failed(why)) if stop.load(Ordering::Acquire) => {
                return Err(refuse(format!("drafter {}: {why}", wanted.kind.name())));
            }
            Err(Unfetched::Failed(why)) => {
                let kind = wanted.kind.name();
                if !unasked {
                    tracing::error!("drafter {kind}: {why}");
                    continue;
                }
                tracing::warn!(
                    "drafter {kind}: the model is loaded without it: {why}. The server tries it \
                     again at its next start; --drafters {kind} fetches it however long that takes"
                );
                let path = dir.below(DOWNLOADS).path(&single.source, &single.file);
                UNFETCHED.lock().unwrap_or_else(|e| e.into_inner()).insert(path, why);
            }
        }
    }
    Ok(())
}

/// Why a drafter was not had.
enum Unfetched {
    NoRoom(String),
    Failed(String),
}

fn get(
    hub: &Hub,
    dir: &Dir,
    wanted: &Wanted,
    single: &'static Single,
    files: &Files,
    skip: &str,
    stop: &AtomicBool,
) -> Result<(), Unfetched> {
    let failed = |why: String| Unfetched::Failed(why);
    let downloads = dir.below(DOWNLOADS);
    let Single { source, file } = single;
    let there = downloads.there(source, file);
    // The download, and what is written of it while it is there: less than it again.
    ares_hub::fetch::has_room(&downloads, (file.bytes - there).saturating_add(file.bytes))
        .map_err(|e| Unfetched::NoRoom(e.to_string()))?;
    if downloads.kept(source, file) != Kept::Ready {
        tracing::info!(
            "drafter {}: {} ({}) of {} at {}, sha256 checked, into {}; it is written in 4 and in 2 \
             bits into {}, and the download is removed then{skip}",
            wanted.kind.name(),
            file.path,
            Bytes(file.bytes),
            source.repository,
            source.revision,
            downloads.root().display(),
            files.dir.display(),
        );
    }
    super::fetch::get(hub, &downloads, source, std::slice::from_ref(file), stop).map_err(
        |error| match error {
            FetchError::Space { .. } => Unfetched::NoRoom(error.to_string()),
            error => failed(error.to_string()),
        },
    )?;
    let path = downloads.path(source, file);
    {
        let gguf = Gguf::open(&path).map_err(|e| failed(e.to_string()))?;
        let full = match wanted.kind {
            Kind::Mtp => Full::mtp(&gguf),
            Kind::Dflash => Full::dflash(&gguf),
        };
        let full = full.ok_or_else(|| failed(format!("{} is no drafter", path.display())))?;
        let levels = files.levels(&full, true);
        make(&full, files, &levels, &wanted.title(), work(stop, true)).map_err(failed)?;
        if levels == [Level::Q4] && files.chosen().is_none() {
            let why = "Q2 is not smaller by a tenth, so nothing was measured";
            files.keep(Choice::Level(Level::Q4), why).map_err(|e| failed(e.to_string()))?;
        }
    }
    // What was written was compared with the download: that has done its part.
    match downloads.remove(source, file) {
        Ok(()) => {
            // Where nothing else is in it.
            let _ = fs::remove_dir(downloads.root());
            tracing::info!("the download {} is removed", path.display());
        }
        Err(error) => tracing::warn!("the download {} stays: {error}", path.display()),
    }
    Ok(())
}

/// The way which drafters draft is measured and judged ([`survey`]): a verdict measured or judged
/// another way is measured again. 4: the MTP block, the DFlash drafter, both and none in one
/// comparison, on English prose, code and tool calls (2026-12-23).
const WEIGH: u32 = 4;

/// Whether the model of `gguf` is a mixture of experts, by its metadata: its layers route among
/// experts (`<architecture>.expert_count`).
pub(super) fn mixture(gguf: &Gguf) -> bool {
    let count = gguf.architecture().and_then(|arch| gguf.u64(&format!("{arch}.expert_count")));
    count.is_some_and(|count| count > 0)
}

/// What a verdict on the drafters of a load holds for: the build of Ares, the devices and what of
/// their memory the load may take, the split, the context, the sequences, the formats of K and V
/// and of the indexer's pooled keys (the one served: a verdict measured with f32 keys does not
/// stand for f16, which spares VRAM and decode time), and `--mtp-window` where it is on (named only
/// then, so that the verdicts of before it stand).
pub(super) fn setup(options: &LoadOptions, gguf: &Gguf) -> String {
    // `ram` is what the operator named, for the model or for the server, never what other models
    // leave of it (`DeviceLoader::load`): that is another number for every set of them. A model that
    // keeps nothing in RAM that its speed or its context follow is not measured again for it.
    let in_ram = mixture(gguf) || crate::plan::AttentionKind::of(gguf).kv_in_ram();
    // Without `--context` a model's default context decides what the load holds; a key
    // without it would reuse a way found for another context.
    let default = options
        .context
        .is_none()
        .then(|| {
            ares_model::architectures::of(gguf)
                .and_then(|architecture| (architecture.shape)(gguf).ok())
                .and_then(|shape| shape.default_context)
        })
        .flatten();
    format!(
        "ares {} devices {} split {:?} shares {:?} ram {:?} vram {} context {:?}{} \
         parallel {:?} kv {:?} keys {:?} window {:?} vocabulary {:?}{}",
        env!("CARGO_PKG_VERSION"),
        hardware(options),
        options.split,
        options.shares,
        options.ram.filter(|_| in_ram),
        super::vram::cap_said(),
        options.context,
        default.map(|tokens| format!(" default {tokens}")).unwrap_or_default(),
        options.parallel,
        options.kv,
        // The mixture's served format: the switch from f32 made the verdicts of f32 loads
        // stale, so they are measured again once (a dense load serves f32 and shares the key).
        crate::plan::SERVED_KEYS,
        options.window,
        options.draft_vocabulary,
        if options.mtp_window { " mtp-window on" } else { "" },
    )
}

/// The devices of a load with `options`: the backend, and of each its number, name and memory. A
/// card that is swapped or added is measured on anew, and so is another machine that shares the
/// models directory. They stay the same while the process runs, so the driver is asked once.
fn hardware(options: &LoadOptions) -> String {
    #[cfg(test)]
    if let Some(said) = tests::hardware() {
        return said;
    }
    static ASKED: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());
    let asked = (options.backend, options.device_backend, &options.devices);
    let asked = format!("{asked:?}");
    let mut known = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = known.get(&asked) {
        return said.clone();
    }
    match super::devices::hardware(options) {
        Ok(said) => known.entry(asked).or_insert(said).clone(),
        // The load says what is wrong with them.
        Err(_) => format!("{:?}", options.devices),
    }
}

/// The lineups of a model with the drafters `kinds` that are compared, in the order they are
/// measured in, and the one that stands without a measurement. `free` is a device the model does
/// not use, where its DFlash drafter may run alone (the MTP block is not built for a device of its
/// own, nor for a drafter on one beside it): it is measured there first, and then beside the head.
///
/// Drafters that were `named` draft, and only the DFlash drafter's place is compared. The MTP block
/// of a dense model alone drafts without a comparison: its weights take little, and it is asked
/// only where that pays.
fn lineups(
    kinds: &[Kind],
    named: bool,
    mixture: bool,
    free: Option<away::Device>,
) -> (Vec<Lineup>, Lineup) {
    let own = free.map_or(Place::Head, Place::Own);
    let all = Lineup::of(kinds, Place::Head);
    let mtp = Lineup::of(&[Kind::Mtp], Place::Head);
    let dflash = Lineup::of(&[Kind::Dflash], own);
    let (mut compared, default) = match (all.mtp, all.dflash.is_some()) {
        (false, true) if named => (vec![dflash], all),
        _ if named => (vec![all], all),
        // Without drafts a dense model is measured as it is loaded with the block.
        (true, true) if !mixture => (vec![all, mtp, Lineup::NONE, dflash], mtp),
        (true, true) => (vec![all, mtp, dflash, Lineup::NONE], mtp),
        (true, false) if mixture => (vec![mtp, Lineup::NONE], mtp),
        (true, false) => (vec![mtp], mtp),
        (false, true) => (vec![dflash, Lineup::NONE], dflash.beside()),
        (false, false) => (vec![Lineup::NONE], Lineup::NONE),
    };
    let beside: Vec<_> =
        compared.iter().filter(|l| l.own().is_some()).map(|l| l.beside()).collect();
    compared.extend(beside);
    (compared, default)
}

/// Which drafters draft with a setup, as its first load measured it.
#[derive(Debug, Clone, PartialEq)]
struct KeptLineup {
    lineup: Lineup,
    /// The lineups it was not told apart from.
    open: Vec<Lineup>,
    /// The first loads that measured it.
    tries: u32,
    setup: String,
    why: String,
    /// This load measures it again against those left open.
    again: bool,
}

impl KeptLineup {
    fn text(&self) -> String {
        let open: Vec<_> = self.open.iter().map(Lineup::to_string).collect();
        format!(
            "{}\nsetup {}\nopen {}\ntries {}\n{}\nmeasured by ares {}. Without this file Ares \
             measures again.\n",
            self.lineup,
            self.setup,
            open.join("; "),
            self.tries,
            self.why,
            env!("CARGO_PKG_VERSION")
        )
    }

    /// What [`KeptLineup::text`] wrote.
    fn read(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let lineup = Lineup::read(lines.next()?)?;
        let setup = lines.next()?.strip_prefix("setup ")?.to_owned();
        let open = lines.next()?.strip_prefix("open ")?;
        let open = open.split("; ").filter(|lineup| !lineup.is_empty()).map(Lineup::read);
        let open = open.collect::<Option<_>>()?;
        let tries = lines.next()?.strip_prefix("tries ")?.parse().ok()?;
        let why = lines.next()?.to_owned();
        Some(Self { lineup, open, tries, setup, why, again: false })
    }

    /// Keeps it as `path`, for this process alone where that cannot be written (`false`).
    fn keep(&self, path: &Path) -> bool {
        let written = write_kept(path, self.text());
        if let Err(error) = &written {
            tracing::warn!("{}: {error}: it is kept only until the server stops", path.display());
        }
        mark_tried(path);
        written.is_ok()
    }

    /// Whether the drafter of `kind` takes part in a load by it.
    fn takes_part(&self, kind: Kind) -> bool {
        self.lineup.has(kind) || (self.again && self.open.iter().any(|open| open.has(kind)))
    }
}

/// The choice among the lineups of a load, and where it is kept.
#[derive(Debug, Clone)]
struct Choosing {
    lineups: Vec<Lineup>,
    default: Lineup,
    path: PathBuf,
    setup: String,
}

impl Choosing {
    /// The choice for a load of the model of `gguf` that may draft with `found`.
    fn of(
        options: &LoadOptions,
        gguf: &Gguf,
        found: &[Wanted],
        dir: &Dir,
    ) -> Result<Self, LoadError> {
        let kinds: Vec<Kind> = found.iter().map(|wanted| wanted.kind).collect();
        let mixture = mixture(gguf);
        // A device the load leaves out is free for the DFlash drafter of a mixture.
        let free = (mixture && kinds.contains(&Kind::Dflash) && options.draft_device.is_none())
            .then(|| away::free_device(options))
            .flatten();
        let mut sources = Vec::new();
        for wanted in found {
            let files = Files::of(dir, gguf, wanted, options)?;
            sources.push(format!("{} {}", wanted.kind.name(), files.about.source));
        }
        let named = options.drafters.is_some();
        let (lineups, default) = lineups(&kinds, named, mixture, free);
        let free = free.map(|(backend, ordinal)| backend.device_name(ordinal));
        let setup = format!(
            "{} weigh {WEIGH} drafters {} named {named} device {:?} free {free:?} backend {:?}",
            setup(options, gguf),
            sources.join(", "),
            options.draft_device,
            options.backend.or(options.device_backend),
        );
        let name = format!("{}.{}{LINEUP}", fingerprint(gguf), hash_of(&setup));
        Ok(Self { lineups, default, path: dir.root().join(DRAFTERS).join(name), setup })
    }

    /// What is kept for it. One that left lineups open is measured again at the first load of a
    /// server's start, up to [`TRIES`] times in all.
    fn kept(&self, mode: Mode) -> Option<KeptLineup> {
        let mut kept = KeptLineup::read(&read_kept(&self.path)?)?;
        let known = |lineup: &Lineup| self.lineups.contains(lineup);
        if kept.setup != self.setup || !known(&kept.lineup) || !kept.open.iter().all(known) {
            return None;
        }
        kept.again = mode == Mode::Decide
            && !kept.open.is_empty()
            && kept.tries < TRIES
            && !tried(&self.path);
        Some(kept)
    }
}

/// Whether this process has tried what is kept as `path` again ([`RETRIED`]).
fn tried(path: &Path) -> bool {
    RETRIED.lock().unwrap_or_else(|e| e.into_inner()).contains(path)
}

/// Notes that this process has tried what is kept as `path`.
fn mark_tried(path: &Path) {
    RETRIED.lock().unwrap_or_else(|e| e.into_inner()).insert(path.to_owned());
}

/// A drafter that takes part in a load.
#[derive(Debug, Clone)]
struct Part {
    wanted: Wanted,
    /// Its files; `None` where there is no directory for them, and it is used as it is.
    files: Option<Files>,
    /// The form chosen of it, or the first of those that are compared.
    form: Choice,
    /// The forms that are compared; empty where one was chosen.
    open: Vec<Choice>,
    /// A verdict held for this setup is tried again.
    again: bool,
}

impl Part {
    /// The drafter in `form`, as the model's loader takes it.
    fn drafter(&self, form: Choice) -> Drafter {
        match (form, &self.files) {
            (Choice::Level(level), Some(files)) => Drafter::File(files.level(level)),
            _ => self.wanted.as_it_is().unwrap_or(Drafter::Dflash),
        }
    }

    /// Where it can be written smaller from: what it was, or of a download, which is not kept, the
    /// largest file written of it.
    fn source(&self, gguf: &Gguf) -> Option<Gguf> {
        match &self.wanted.origin {
            Origin::Official(_) => {
                let files = self.files.as_ref()?;
                let level = Level::ALL.into_iter().find(|level| files.has(*level))?;
                Gguf::open(files.level(level)).ok()
            }
            _ => open_source(&self.wanted, gguf).ok(),
        }
    }

    /// The next smaller form than `form`, and the bytes it saves.
    fn smaller(&self, gguf: &Gguf, form: Choice) -> Option<(Level, u64)> {
        self.files.as_ref()?;
        let source = self.source(gguf)?;
        let full = Full::of(&source)?;
        let bytes = match form {
            Choice::AsItIs => full.bytes(),
            Choice::Level(level) => full.bytes_at(level),
            Choice::Without => return None,
        };
        let below = |level: &Level| match form {
            Choice::AsItIs => true,
            Choice::Level(from) => from == Level::Q4 && *level == Level::Q2,
            Choice::Without => false,
        };
        let saved = |level: Level| (level, bytes.saturating_sub(full.bytes_at(level)));
        // As [`worth`]: a tenth at least.
        let worth = |(_, saved): &(Level, u64)| saved.saturating_mul(10) >= bytes && *saved > 0;
        Level::ALL.into_iter().filter(below).map(saved).find(worth)
    }

    /// Writes the file of `level`, where it is not there.
    fn write(&self, gguf: &Gguf, level: Level, stop: &AtomicBool) -> Result<(), String> {
        let files = self.files.as_ref().ok_or("there is no directory for it")?;
        if files.has(level) {
            return Ok(());
        }
        let source = self.source(gguf).ok_or("what it is made from is not there")?;
        let full = Full::of(&source).ok_or("what it is made from is no drafter")?;
        make(&full, files, &[level], &self.wanted.title(), work(stop, false))
    }
}

/// What a load does about its drafters.
#[derive(Debug)]
struct Plan {
    /// The options, without those of drafting where nothing drafts.
    options: LoadOptions,
    /// Files of no kind known here, which the load refuses.
    others: Vec<Drafter>,
    parts: Vec<Part>,
    /// The drafters of the default lineup that take no part, for where what was chosen does not
    /// load.
    stand_by: Vec<Part>,
    asks: Asks,
    /// Where the verdict on the lineups is kept, for which setup, and how often it was measured
    /// with this load.
    keep: Option<(PathBuf, String, u32)>,
    /// The choice among the lineups, where there is one.
    choice: Option<Choosing>,
    /// The model is a mixture, which has more of its experts in VRAM without a drafter.
    mixture: bool,
    /// What is left out of the load before it begins, and why.
    left_out: Vec<LeftOut>,
    /// Nothing is chosen: the drafters (`others`) are left to the load as the options name them
    /// (a file of no kind known here), which loads once and
    /// refuses what it refuses.
    as_is: bool,
}

impl Plan {
    fn part(&self, kind: Kind) -> Option<&Part> {
        self.parts.iter().chain(&self.stand_by).find(|part| part.wanted.kind == kind)
    }

    /// Keeps that `lineup` drafts with the setup of the load, since what was to draft (`gave_way`)
    /// did not load, where that is the drafters' own; what did not load is tried again at the first
    /// load after the server starts. A lack of room beside another model or a device that lost
    /// room keeps nothing: the next load tries it again.
    fn hold_fallback(&self, lineup: Lineup, gave_way: &[GaveWay]) {
        let other = |gave: &&GaveWay| gave.blame != Some(Blame::Drafter);
        if let Some(gave) = gave_way.iter().find(other) {
            let why = match &gave.blame {
                Some(Blame::Other(why)) => why.as_str(),
                _ => "it had no room beside the other models",
            };
            tracing::warn!(
                "drafters {}: did not load, and nothing is kept, since that says nothing of it \
                 ({why}): the next load tries it again",
                gave.lineup
            );
            return;
        }
        let failed: Vec<Lineup> = gave_way.iter().map(|gave| gave.lineup).collect();
        let knows = |choice: &&Choosing| {
            choice.lineups.contains(&lineup) && failed.iter().all(|l| choice.lineups.contains(l))
        };
        if let Some(choice) = self.choice.as_ref().filter(knows) {
            let said = |gave: &GaveWay| format!("{} does not load: {}", gave.lineup, gave.why);
            let kept = KeptLineup {
                lineup,
                open: failed,
                tries: TRIES - 1,
                setup: choice.setup.clone(),
                why: super::join(gave_way.iter().map(said), "; ").replace('\n', " "),
                again: false,
            };
            kept.keep(&choice.path);
            tracing::warn!(
                "drafters: {}, since what was chosen does not load with these devices and options; \
                 later loads with them take it, and the first load after the server starts tries \
                 {} again ({})",
                drafts_said(lineup),
                super::join(kept.open.iter(), " and "),
                choice.path.display()
            );
            return;
        }
        for gave in gave_way {
            // Of two that do not fit together each may fit alone, so nothing is kept of either.
            if let ([kind], Some(blame)) = (&gave.lineup.kinds()[..], &gave.blame)
                && let Some(files) = self.part(*kind).and_then(|part| part.files.as_ref())
            {
                hold_without(files, &format!("no form of it loads: {}", gave.why), blame);
            }
        }
    }
}

/// `wanted` as it takes part in a load, or why it is not there; `dir` is the models directory, or why
/// there is none.
fn part(
    gguf: &Gguf,
    options: &LoadOptions,
    wanted: &Wanted,
    dir: &Result<Dir, String>,
    mode: Mode,
    stop: &AtomicBool,
) -> Result<Result<Part, String>, LoadError> {
    let files = match dir {
        Ok(dir) => Some(Files::of(dir, gguf, wanted, options)?),
        Err(_) => None,
    };
    let of = files.as_ref().ok_or(dir.as_ref().err().map_or("", String::as_str));
    let named = options.drafters.is_some();
    let (state, again) = state(gguf, wanted, of, dir.as_ref().ok(), mode, named, stop)?;
    let (form, open) = match state {
        State::Settled(form) => (form, Vec::new()),
        State::Open(forms) => (forms[0], forms),
        State::Missing(why) => return Ok(Err(why)),
    };
    Ok(Ok(Part { wanted: wanted.clone(), files, form, open, again }))
}

/// The plan of a load with `options`, whose model file is there; `None` where nothing drafts.
fn plan(options: &LoadOptions, mode: Mode, stop: &AtomicBool) -> Result<Option<Plan>, LoadError> {
    let dir = names::dir(options).map_err(|error| match error {
        LoadError::Options(why) => why,
        error => error.to_string(),
    });
    plan_in(options, dir, mode, stop)
}

/// [`plan`] with the models directory `dir`, or why there is none.
fn plan_in(
    options: &LoadOptions,
    dir: Result<Dir, String>,
    mode: Mode,
    stop: &AtomicBool,
) -> Result<Option<Plan>, LoadError> {
    let gguf = super::open(options)?;
    let implemented = gguf.architecture().is_some_and(super::is_implemented);
    if !implemented || options.drafters.as_ref().is_some_and(Vec::is_empty) {
        return Ok(None);
    }
    // A file with the older block by default is left out like a block that does not pay: the
    // options of drafting are dropped, not refused.
    let older = older_by_default(options, &gguf);
    if let Some(named) = older {
        let by_name = options.named.is_some();
        tracing::warn!("{}", older_said(named, "the model file's MTP block", by_name, true));
    }
    let (mut found, others) = wanted(options, &gguf)?;
    let nothing = Forms { mtp: Choice::AsItIs, dflash: Choice::AsItIs };
    let mut plan = Plan {
        options: options.clone(),
        others,
        parts: Vec::new(),
        asks: Asks {
            lineups: vec![Lineup::NONE],
            default: Lineup::NONE,
            open: Vec::new(),
            forms: nothing,
            fallbacks: Vec::new(),
            yields: options.drafters.is_none(),
            beside: false,
        },
        stand_by: Vec::new(),
        keep: None,
        choice: None,
        mixture: mixture(&gguf),
        left_out: Vec::new(),
        as_is: false,
    };
    if found.is_empty() && older.is_none() {
        // Nothing to choose: what is left to the load is loaded as it is, and drafts.
        plan.as_is = true;
        return Ok((!plan.others.is_empty()).then_some(plan));
    }
    // Nothing drafts where the older block is left out: what the load is asked is checked by
    // the load, without the options of drafting.
    if mode == Mode::Decide && !found.is_empty() {
        check(&gguf, options)?;
    }
    let named = options.drafters.is_some();
    if older.is_some() {
        let why = "the model file's MTP block is the older one, which drafts only when named";
        plan.left_out.push(LeftOut { name: "mtp".to_owned(), why: why.to_owned(), named: false });
    }
    let choosing = |found: &[Wanted]| match &dir {
        Ok(dir) if !found.is_empty() => Choosing::of(options, &gguf, found, dir).map(Some),
        _ => Ok(None),
    };
    // What the first load with this setup measured not to draft takes no part, and nothing is
    // written of it. Where a drafter that does is not there, the choice is the one among the others,
    // which is kept apart from the one among all.
    let mut dflash_missing = false;
    let (choice, kept) = loop {
        let choice = choosing(&found)?;
        let kept = choice.as_ref().and_then(|choice| choice.kept(mode));
        let takes = |wanted: &&Wanted| kept.as_ref().is_none_or(|k| k.takes_part(wanted.kind));
        let mut gone = None;
        for wanted in found.iter().filter(takes) {
            if plan.part(wanted.kind).is_some() {
                continue;
            }
            if let Some(said) = older_block(options, &gguf, wanted) {
                tracing::warn!("{said}");
            }
            match part(&gguf, options, wanted, &dir, mode, stop)? {
                Ok(part) => plan.parts.push(part),
                Err(why) => {
                    let kind = wanted.kind.name();
                    match named {
                        true => tracing::warn!(
                            "--drafters names {kind}, and this load leaves it out: {why}"
                        ),
                        false => {
                            tracing::warn!("the model is loaded without the drafter {kind}: {why}")
                        }
                    }
                    plan.left_out.push(LeftOut { name: kind.to_owned(), why, named });
                    dflash_missing |= wanted.kind == Kind::Dflash;
                    gone = Some(wanted.kind);
                    break;
                }
            }
        }
        if mode == Mode::Decide && stop.load(Ordering::Acquire) {
            return Err(refuse("stopped before the model was loaded"));
        }
        let Some(gone) = gone else { break (choice, kept) };
        found.retain(|wanted| wanted.kind != gone);
    };
    plan.parts.sort_by_key(|part| part.wanted.kind as usize);
    if let (Some(choice), Some(kept)) = (&choice, &kept) {
        plan.parts.retain(|part| kept.takes_part(part.wanted.kind));
        for wanted in found.iter().filter(|wanted| !kept.takes_part(wanted.kind)) {
            let why = format!(
                "the first load with these devices and options measured {} the better choice ({})",
                kept.lineup,
                choice.path.display()
            );
            let name = wanted.kind.name().to_owned();
            plan.left_out.push(LeftOut { name, why, named: false });
            // It stands by where the default needs it: as it is, and nothing is written for it.
            if choice.default.has(wanted.kind)
                && let Ok(part) = part(&gguf, options, wanted, &dir, Mode::UseKept, stop)?
            {
                plan.stand_by.push(part);
            }
        }
    }
    // The DFlash drafter's device is no mistake of the operator's where the load leaves the
    // drafter out (a verdict kept for this setup, a fetch that failed).
    if dflash_missing && plan.options.draft_device.take().is_some() {
        tracing::warn!("--draft-device is left out of this load, which has no DFlash drafter");
    }
    let kinds: Vec<Kind> = plan.parts.iter().map(|part| part.wanted.kind).collect();
    if kinds.is_empty() && plan.others.is_empty() {
        // Options of drafting are no mistake of the operator's when there is nothing to draft with.
        for (name, named) in [
            ("--window", plan.options.window.take().is_some()),
            ("--draft-vocab", plan.options.draft_vocabulary.take().is_some()),
        ] {
            if named {
                tracing::warn!("{name} is left out of this load, which has no drafter");
            }
        }
    }
    (plan.asks.lineups, plan.asks.default) = match (&choice, &kept) {
        (Some(choice), Some(kept)) => {
            let path = choice.path.display();
            if choice.lineups.len() > 1 && !kept.again {
                tracing::info!(
                    "drafters: {}, as the first load with these devices and options measured \
                     ({path}; without that file the next load measures again)",
                    drafts_said(kept.lineup)
                );
            }
            if kept.again {
                plan.keep = Some((choice.path.clone(), choice.setup.clone(), kept.tries + 1));
                // First what was left open: where that does not load, nothing is measured.
                let compared = kept.open.iter().copied().chain([kept.lineup]);
                (compared.collect(), kept.lineup)
            } else {
                (vec![kept.lineup], kept.lineup)
            }
        }
        (Some(choice), None) if mode == Mode::Decide => {
            plan.keep = Some((choice.path.clone(), choice.setup.clone(), 1));
            (choice.lineups.clone(), choice.default)
        }
        // Nothing is measured, or could be kept.
        (Some(choice), None) => (vec![choice.default], choice.default),
        (None, _) => {
            let (_, default) = lineups(&kinds, named, plan.mixture, None);
            (vec![default], default)
        }
    };
    // What is loaded where that does not load. A drafter on a device of its own has its own way
    // (`load`).
    let own = matches!(plan.options.draft_device, Some(DraftDevice::Own(..)));
    plan.asks.fallbacks = if named {
        // Of two that do not fit together the one that fits.
        let each = [Kind::Mtp, Kind::Dflash].map(|kind| Lineup::of(&[kind], Place::Head));
        each.into_iter().filter(|_| kinds.len() == 2 && !own).collect()
    } else if own || !plan.others.is_empty() {
        Vec::new()
    } else {
        let default = choice.as_ref().map_or(plan.asks.default, |choice| choice.default);
        let there = default.kinds().into_iter().all(|kind| plan.part(kind).is_some());
        std::iter::once(default).filter(|_| there).chain([Lineup::NONE]).collect()
    };
    plan.choice = choice;
    for part in plan.stand_by.iter().chain(&plan.parts) {
        plan.asks.forms.set(part.wanted.kind, part.form);
        if !part.open.is_empty() {
            plan.asks.open.push((part.wanted.kind, part.open.clone()));
        }
    }
    Ok(Some(plan))
}

/// What drafts with `lineup`, for the log.
fn drafts_said(lineup: Lineup) -> String {
    match lineup.kinds().len() {
        0 => "the model drafts with none".to_owned(),
        1 => format!("{lineup} drafts"),
        _ => format!("{lineup} draft together"),
    }
}

/// What the opening words of a first start say of how to do without it, where the drafters were
/// `named` or not.
fn skip(named: bool) -> &'static str {
    match named {
        false => {
            "It chooses a drafter: a small helper that guesses the next words, so\nthat replies \
             come faster. To start at once without one, add\n  --drafters none"
        }
        true => {
            "It chooses how to use the drafter: a small helper that guesses the next\nwords, so \
             that replies come faster. To start at once without one, replace\nwhat --drafters \
             names now by\n  --drafters none"
        }
    }
}

/// The line of the log that says what a first load measures, how long that may take and how to
/// skip it.
fn announced(plan: &Plan) -> String {
    let asks = &plan.asks;
    let form_of = |(kind, forms): &(Kind, Vec<Choice>)| {
        let part = plan.parts.iter().find(|part| part.wanted.kind == *kind);
        let title = part.map_or_else(String::new, |part| part.wanted.title());
        let form_said = |form: &Choice| match part.and_then(|part| part.files.as_ref()) {
            Some(files) => files.said(*form),
            None => form.title().to_owned(),
        };
        let forms = super::join(forms.iter().map(form_said), ", ");
        format!("the {} drafter ({title}: {forms})", kind.name())
    };
    let mut what = Vec::new();
    if !asks.open.is_empty() {
        let forms = super::join(asks.open.iter().map(form_of), " and of ");
        what.push(format!("the form that is kept of {forms}, by the drafts that are right"));
    }
    if asks.lineups.len() > 1 {
        let lineups = super::join(asks.lineups.iter(), "; ");
        what.push(format!("what drafts, by the speed of the answers ({lineups})"));
    }
    let skip = match (plan.options.drafters.is_some(), asks.lineups.len() > 1) {
        (false, true) => "--drafters with one of these names what drafts and skips the comparison",
        (true, true) => {
            "--draft-device says where the DFlash drafter runs and skips the comparison"
        }
        (_, false) => "--drafters none loads without a drafter and measures nothing",
    };
    format!(
        "drafters: this first load with these devices and options measures {}. It takes at most {} \
         minutes beside the load itself, and what it finds is kept for later loads; what it leaves \
         open is measured again at a later start of the server. {}",
        super::join(what.iter(), ", and "),
        survey::LIMIT.as_secs() / 60,
        skip
    )
}

/// Loads a model with each of its drafters as chosen before, or chosen now; `one` loads it as its
/// options say, and `rooms` reads what its devices hold ([`super::vram::rooms`]), against which a
/// failed load is blamed ([`Blame`]). The model says what it drafts with and what was left out
/// ([`Loaded::drafting`]); where `--drafters` names a drafter that is left out, every load warns.
/// `beside`: other models of the server are loaded.
pub(super) fn load(
    options: &LoadOptions,
    mode: Mode,
    beside: bool,
    stop: &AtomicBool,
    rooms: &dyn Fn(&LoadOptions) -> Option<Rooms>,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let named = options.drafters.as_ref().is_some_and(|list| !list.is_empty());
    if !beside {
        alone(options);
    }
    let Some(mut plan) = plan(options, mode, stop)? else { return one(options) };
    plan.asks.beside = beside;
    if plan.as_is {
        let active = plan.others.iter().map(name_of).collect();
        let drafting = Drafting { active, left_out: plan.left_out };
        return Ok(one(&plan.options)?.with_drafting(drafting));
    }
    if plan.asks.measures() {
        tracing::info!("{}", announced(&plan));
        crate::progress::total(super::open(options)?.file_size());
        // Of what drafts, or of the form of a drafter, which is kept apart.
        let again = plan.keep.as_ref().is_some_and(|(_, _, tries)| *tries > 1)
            || plan.parts.iter().any(|part| part.again);
        crate::progress::first_start(plan.asks.most(), again, skip(named));
        crate::progress::begin_tries(plan.asks.steps(), plan.asks.decisions());
    }
    let mut real = Real {
        plan: &plan,
        gguf: super::open(options)?,
        writes: mode == Mode::Decide,
        stop,
        rooms,
        one,
        loaded: None,
        texts: [None; 2],
        last: None,
        alone_failed: false,
        verdict: None,
    };
    let found = survey::survey(&plan.asks, &mut real);
    let alone_failed = real.alone_failed;
    let (before, verdict) = (real.loaded.take(), real.verdict.take());
    let left = |kind: Kind, why: String| LeftOut { name: kind.name().to_owned(), why, named };
    let mut left_out = plan.left_out.clone();
    let (loaded, active) = match found {
        Ok(Found { lineup, forms, shrunk, gave_way, undecided }) => {
            let loaded = before.expect("the survey left it loaded");
            if !gave_way.is_empty() {
                plan.hold_fallback(lineup, &gave_way);
            }
            // What stood by drafts now.
            let drafts = |name: &str| lineup.kinds().iter().any(|kind| kind.name() == name);
            left_out.retain(|out| out.named || !drafts(&out.name));
            for part in plan.parts.iter().chain(&plan.stand_by) {
                let kind = part.wanted.kind;
                if !lineup.has(kind) {
                    if left_out.iter().any(|out| out.name == kind.name()) {
                        continue;
                    }
                    if let Some(gave) = gave_way.iter().rev().find(|gave| gave.lineup.has(kind)) {
                        let why = match gave.blame {
                            Some(_) => format!("the load with it failed: {}", gave.why),
                            None => {
                                format!("no room for it beside the other models: {}", gave.why)
                            }
                        };
                        left_out.push(left(kind, why));
                        continue;
                    }
                    let why = verdict.clone().or_else(|| undecided.clone()).unwrap_or_else(|| {
                        format!(
                            "nothing was measured with these devices and options, and by default {}",
                            drafts_said(lineup)
                        )
                    });
                    left_out.push(LeftOut { named: false, ..left(kind, why) });
                    continue;
                }
                let Some(files) = &part.files else { continue };
                match &shrunk {
                    Some((why, blame)) if forms.get(kind) != part.form => {
                        hold(files, forms.get(kind), why, blame, part.form);
                    }
                    // A verdict tried again whose drafter loaded as it was chosen goes; one that
                    // was chosen again went with the choice.
                    _ if part.again && part.open.is_empty() => files.drop_held(),
                    _ => {}
                }
            }
            let kinds = lineup.kinds().into_iter().map(|kind| kind.name().to_owned());
            (loaded, kinds.chain(plan.others.iter().map(name_of)).collect())
        }
        // Another model of this server makes room, and a stop loads nothing.
        Err(Failed::Load(LoadError::NoRoom(why))) => return Err(LoadError::NoRoom(why)),
        Err(failed) => {
            let drafts = !plan.parts.is_empty() || !plan.others.is_empty();
            let (error, no_form) = match failed {
                Failed::NoForm(lineup, error, blame) => (error, Some((lineup, blame))),
                Failed::Load(error) => (error, None),
            };
            if !drafts || alone_failed || stop.load(Ordering::Acquire) {
                return Err(error);
            }
            if let Some(before) = before {
                before.unload();
            }
            // A drafter on a device of its own is loaded beside the head before the model goes
            // without it: what failed there says nothing of the drafter beside the head.
            if let Some(DraftDevice::Own(device, backend)) = plan.options.draft_device {
                // The backend where the options name it; the load's default is not probed again.
                let name = backend
                    .or(options.device_backend)
                    .or(options.backend)
                    .map_or_else(|| format!("device {device}"), |b| b.device_name(device));
                tracing::warn!(
                    "drafter dflash: the load with it on {name}, a device of its own, failed, so \
                     it is loaded beside the model's head: {error}"
                );
                let at_head =
                    LoadOptions { draft_device: Some(DraftDevice::Head), ..options.clone() };
                return load(&at_head, mode, beside, stop, rooms, one);
            }
            // A drafter is never the reason a model is not served.
            tracing::warn!(
                "the model is loaded without its drafters, since the load with them failed: {error}"
            );
            crate::progress::another_load();
            let plain = one(&plain(&plan.options))?;
            // Only now can it be the drafter's: the model loads without it with this setup. Its
            // verdict is kept where the failure is its own (#302).
            let kinds = no_form.as_ref().map_or_else(Vec::new, |(lineup, _)| lineup.kinds());
            for part in &plan.parts {
                let kind = part.wanted.kind;
                let Some((_, blame)) = no_form.as_ref().filter(|_| kinds.contains(&kind)) else {
                    left_out.push(left(kind, format!("the load with it failed: {error}")));
                    continue;
                };
                let why = match kinds.len() {
                    1 => format!("no form of it loads: {error}"),
                    _ => format!("no form of the drafters loads together: {error}"),
                };
                left_out.push(left(kind, why.clone()));
                // Of two that do not fit together each may fit alone, so nothing is kept of either.
                if let (Some(files), 1) = (&part.files, kinds.len()) {
                    hold_without(files, &why, blame);
                }
            }
            for other in &plan.others {
                let why = format!("the load with it failed: {error}");
                left_out.push(LeftOut { name: name_of(other), why, named });
            }
            (plain, Vec::new())
        }
    };
    for files in plan.parts.iter().filter(|part| part.again).filter_map(|part| part.files.as_ref())
    {
        files.mark_retried();
    }
    let missed: Vec<_> = left_out.iter().filter(|out| out.named).collect();
    if !missed.is_empty() {
        tracing::warn!(
            "--drafters names {}, and the model is served without {}: {}",
            super::join(missed.iter().map(|out| out.name.as_str()), ", "),
            if missed.len() == 1 { "it" } else { "them" },
            super::join(missed.iter().map(|out| format!("{}: {}", out.name, out.why)), "; "),
        );
    }
    Ok(loaded.with_drafting(Drafting { active, left_out }))
}

/// Notes that the model of `options` is loaded with no other beside it: what had no room beside one
/// ([`BESIDE`]) is tried again.
fn alone(options: &LoadOptions) {
    let mut waits = BESIDE.lock().unwrap_or_else(|e| e.into_inner());
    if waits.is_empty() {
        return;
    }
    let (Ok(gguf), Ok(dir)) = (super::open(options), names::dir(options)) else { return };
    let model = fingerprint(&gguf);
    let mut tried = RETRIED.lock().unwrap_or_else(|e| e.into_inner());
    waits.retain(|path| {
        let ours = path.starts_with(dir.root())
            && path.file_name().is_some_and(|name| name.to_string_lossy().starts_with(&model));
        if ours {
            tried.remove(path);
        }
        !ours
    });
}

/// Keeps `form` of a drafter for the setup of the load, which loaded where the one chosen
/// (`chosen`) did not, `why`, where that is the drafter's own.
fn hold(files: &Files, form: Choice, why: &str, blame: &Blame, chosen: Choice) {
    let kind = files.kind.name();
    let (form_said, chosen) = (form.title(), chosen.title());
    if let Blame::Other(not) = blame {
        tracing::warn!(
            "drafter {kind}: loaded with {form_said}, since {chosen} did not load, and nothing is \
             kept, since that says nothing of the drafter ({not}): the next load tries {chosen} \
             again"
        );
        return;
    }
    let text = format!(
        "{chosen} does not load: {why}\nby ares {}. Without this file Ares tries it again.",
        env!("CARGO_PKG_VERSION")
    );
    let path = files.held_file();
    match files.keep_held(form, None, &text) {
        Ok(()) => tracing::warn!(
            "drafter {kind}: loaded with {form_said}, since {chosen} does not load with these \
             devices and options; later loads with them take it ({}; the first load after the \
             server starts tries {chosen} again): {why}",
            path.display()
        ),
        Err(e) => tracing::warn!(
            "drafter {kind}: loaded with {form_said}, since {chosen} does not load with these \
             devices and options; that is kept only until the server stops ({}: {e}): {why}",
            path.display()
        ),
    }
}

/// Keeps that the model is loaded without a drafter of which no form loads with the setup of the
/// load, where that is the drafter's own.
fn hold_without(files: &Files, why: &str, blame: &Blame) {
    if let Blame::Other(not) = blame {
        tracing::warn!(
            "drafter {}: no form of it loaded, and nothing is kept, since that says nothing of the \
             drafter: {not}; the next load tries it again",
            files.kind.name()
        );
        return;
    }
    let why = format!(
        "{why}\nmodel {} and drafter {}, by ares {}. Without this file Ares tries again.",
        files.about.model,
        files.about.source,
        env!("CARGO_PKG_VERSION")
    );
    match files.keep_held(Choice::Without, None, &why) {
        Ok(()) => tracing::warn!(
            "no form of the drafter loads with these devices and options, and later loads with \
             them leave it out ({}; the first load after the server starts tries it again, and so \
             does a load after that file is deleted)",
            files.held_file().display()
        ),
        Err(e) => {
            tracing::warn!(
                "no form of the drafter loads with these devices and options, which is kept only \
                 until the server stops ({}: {e})",
                files.held_file().display()
            );
        }
    }
}

/// A drafter as `/props` names it: its kind, or the file of one whose kind is not known.
fn name_of(drafter: &Drafter) -> String {
    match drafter {
        Drafter::Mtp => Kind::Mtp.name().to_owned(),
        Drafter::Dflash => Kind::Dflash.name().to_owned(),
        Drafter::File(path) => Gguf::open(path)
            .ok()
            .and_then(|file| Full::of(&file).map(|full| full.kind().name().to_owned()))
            .unwrap_or_else(|| path.display().to_string()),
    }
}

/// `options` without a drafter, and without the options of drafting.
pub(super) fn plain(options: &LoadOptions) -> LoadOptions {
    LoadOptions {
        drafters: Some(Vec::new()),
        window: None,
        draft_vocabulary: None,
        draft_device: None,
        ..options.clone()
    }
}

/// The bench of a real load.
struct Real<'a, 'o> {
    plan: &'a Plan,
    gguf: Gguf,
    /// Whether files are written ([`Mode::Decide`]).
    writes: bool,
    stop: &'a AtomicBool,
    /// What the devices hold ([`super::vram::rooms`]).
    rooms: &'a dyn Fn(&LoadOptions) -> Option<Rooms>,
    one: &'a mut (dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError> + 'o),
    loaded: Option<Loaded>,
    /// The texts the first form of each drafter was measured on, which the others are measured on
    /// too.
    texts: [Option<usize>; 2],
    /// What the devices held when the last load began and when it had failed.
    last: Option<(Option<Rooms>, Option<Rooms>)>,
    /// The last load was of the model without drafters, and failed: they are not at fault.
    alone_failed: bool,
    /// Which lineup drafts, in words, once it is decided.
    verdict: Option<String>,
}

impl Real<'_, '_> {
    fn part(&self, kind: Kind) -> Option<&Part> {
        self.plan.part(kind)
    }

    /// The options of a load with `lineup` in `forms`.
    fn options(&self, lineup: Lineup, forms: Forms) -> LoadOptions {
        let of_kind = |kind: Kind| self.part(kind).map(|part| part.drafter(forms.get(kind)));
        let mut list: Vec<Drafter> = lineup.kinds().into_iter().filter_map(of_kind).collect();
        list.extend(self.plan.others.iter().cloned());
        if list.is_empty() {
            return plain(&self.plan.options);
        }
        let draft_device = match lineup.dflash {
            None => None,
            Some(Place::Head) => self.plan.options.draft_device,
            Some(Place::Own((_, ordinal))) => Some(DraftDevice::Own(ordinal, None)),
        };
        LoadOptions { drafters: Some(list), draft_device, ..self.plan.options.clone() }
    }
}

impl Bench for Real<'_, '_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn load(&mut self, lineup: Lineup, forms: Forms) -> Result<u32, LoadError> {
        if let Some(before) = self.loaded.take() {
            before.unload();
        }
        crate::progress::another_load();
        for kind in lineup.kinds() {
            if let (Choice::Level(level), Some(part)) = (forms.get(kind), self.part(kind))
                && self.writes
                && let Err(why) = part.write(&self.gguf, level, self.stop)
            {
                tracing::warn!("drafter {}: {why}", kind.name());
            }
        }
        let options = self.options(lineup, forms);
        let before = (self.rooms)(&options);
        let loaded = (self.one)(&options);
        // Read when the failed load has given its memory back, as the plan read it before.
        self.last = loaded.is_err().then(|| (before, (self.rooms)(&options)));
        self.alone_failed = loaded.is_err() && options.drafters.as_ref().is_some_and(Vec::is_empty);
        let loaded = loaded?;
        let context = loaded.runtime.models().first().map_or(0, |card| card.context_length);
        self.loaded = Some(loaded);
        Ok(context)
    }

    fn blame(&mut self) -> Blame {
        let (before, after) = self.last.take().unwrap_or_default();
        blame_of(before.as_ref(), after.as_ref())
    }

    fn smaller(&mut self, lineup: Lineup, forms: Forms) -> Option<Forms> {
        let next = |kind: Kind| {
            let (level, saved) = self.part(kind)?.smaller(&self.gguf, forms.get(kind))?;
            Some((kind, level, saved))
        };
        let mut next: Vec<_> = lineup.kinds().into_iter().filter_map(next).collect();
        next.sort_by_key(|(_, _, saved)| std::cmp::Reverse(*saved));
        for (kind, level, _) in next {
            let part = self.part(kind)?;
            let there = part.files.as_ref().is_some_and(|files| files.has(level));
            if !there && !self.writes {
                continue;
            }
            match part.write(&self.gguf, level, self.stop) {
                Ok(()) => {
                    let mut forms = forms;
                    forms.set(kind, Choice::Level(level));
                    return Some(forms);
                }
                Err(why) => tracing::warn!("drafter {}: {why}", kind.name()),
            }
        }
        None
    }

    fn right(&mut self, kind: Kind, time: Duration) -> Result<Option<Measured>, LoadError> {
        let Some(loaded) = self.loaded.as_ref().filter(|_| !self.stopped()) else {
            return Ok(None);
        };
        let begun = Instant::now();
        crate::progress::phase("measuring");
        crate::progress::doing("writing texts and counting the guesses that are right");
        let texts = self.texts[kind as usize];
        let options = &self.plan.options;
        let found = acceptance::measure(loaded, kind, options, texts, time, self.stop)?;
        if let Some(found) = found {
            let seconds = begun.elapsed().as_secs_f64();
            tracing::info!("drafter {}: {found}, in {seconds:.1} s", kind.name());
            crate::progress::came_out(&match found.counts() {
                true => format!("{}: {:.2} of 3 guesses are right", kind.name(), found.right()),
                false => format!("{}: too few guesses to say anything", kind.name()),
            });
        }
        self.texts[kind as usize] = texts.or(found.map(|found| found.texts));
        Ok(found)
    }

    fn speed(
        &mut self,
        drafts: bool,
        asked: &mut Option<Asked>,
        time: Time,
    ) -> Result<Within, LoadError> {
        let Some(loaded) = self.loaded.as_ref().filter(|_| !self.stopped()) else {
            return Ok(Within::Stopped);
        };
        crate::progress::phase("measuring");
        crate::progress::doing("answering questions against the clock");
        acceptance::speed_within(loaded, drafts, asked, time, self.stop)
    }

    fn none_with_any(&self, context: u32) -> bool {
        let useful = context >= crate::recommend::USEFUL_CONTEXT;
        !self.plan.mixture && (useful || self.plan.options.context.is_some())
    }

    fn warms_up(&self) -> bool {
        self.plan.mixture
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn chosen(&mut self, kind: Kind, chosen: &Chosen) {
        let files = self.part(kind).and_then(|part| part.files.as_ref());
        let Some(files) = files else { return };
        keep_chosen(files, chosen);
    }

    fn decided(&mut self, verdict: &Verdict) {
        let said = drafts_said(verdict.lineup);
        self.verdict = Some(format!("the first load measured: {said} ({})", verdict.said));
        let Some((path, setup, tries)) = &self.plan.keep else { return };
        // What did not load says that at once and takes no measurement: it is tried again at every
        // start of the server, and what was measured only so often.
        let measured = |open: &&Lineup| !verdict.unloaded.contains(open);
        let measured: Vec<Lineup> = verdict.open.iter().filter(measured).copied().collect();
        let (open, tries) = match (measured.is_empty(), *tries < TRIES) {
            (true, _) => (verdict.unloaded.clone(), TRIES - 1),
            (false, true) => (verdict.open.clone(), *tries),
            (false, false) if verdict.unloaded.is_empty() => (verdict.open.clone(), *tries),
            (false, false) => (verdict.unloaded.clone(), TRIES - 1),
        };
        // The speeds, without how they were counted and how they compare.
        let speeds = verdict.said.split("; ").filter(|part| part.contains(" tok/s"));
        let speeds = speeds.map(|part| {
            let part = part.split(" (").next().unwrap_or(part).split(" in ").next().unwrap_or(part);
            match part.split_once(", prompts ") {
                Some((written, read)) => format!("{written} written, {read} read"),
                None => part.to_owned(),
            }
        });
        let speeds = super::join(speeds, "; ");
        crate::progress::decided(format!("answering {} ({speeds})", verdict.lineup.words()));
        let mut more = String::new();
        if !measured.is_empty() {
            let next = match tries < TRIES && open.contains(&measured[0]) {
                true => format!(
                    "which the first load after the server starts measures again (try {tries} of \
                     {TRIES})"
                ),
                false => format!("and kept after {TRIES} tries"),
            };
            more = format!("; left open: {}, {next}", super::join(measured.iter(), " and "));
        }
        if !verdict.unloaded.is_empty() {
            more += &format!(
                "; the first load after the server starts tries {} again{}",
                super::join(verdict.unloaded.iter(), " and "),
                if verdict.no_room {
                    ", and so does one with no other model beside it"
                } else {
                    ""
                }
            );
        }
        tracing::info!("drafters: {said} ({}){more}", verdict.said);
        let settled = open.is_empty() || tries >= TRIES;
        let kept = KeptLineup {
            lineup: verdict.lineup,
            open,
            tries,
            setup: setup.clone(),
            why: verdict.said.replace('\n', " "),
            again: false,
        };
        if kept.keep(path) && settled {
            crate::progress::settled(survey::WHAT);
            // The form of a drafter that drafts no more is not measured either.
            for kind in [Kind::Mtp, Kind::Dflash] {
                if !verdict.lineup.has(kind) {
                    crate::progress::settled(kind.name());
                }
            }
        }
        if verdict.no_room {
            BESIDE.lock().unwrap_or_else(|e| e.into_inner()).insert(path.clone());
        }
    }
}

/// Keeps the form of a drafter that was `chosen`, and says so. What was decided is kept for the
/// model file; what was not, for the setup of the load alone ([`Files::keep_held`]) where why is the
/// drafter's own ([`Blame`]), else not at all.
fn keep_chosen(files: &Files, chosen: &Chosen) {
    let kind = files.kind.name();
    let form = chosen.form;
    let measured = super::join(
        chosen.measured.iter().map(|(form, measured)| format!("{}: {measured}", form.title())),
        "; ",
    );
    let about = format!(
        "model {} and drafter {}, measured by ares {}. Without this file Ares measures again.",
        files.about.model,
        files.about.source,
        env!("CARGO_PKG_VERSION")
    );
    let (why, late) = match &chosen.how {
        How::Decided => {
            tracing::info!("drafter {kind}: {} is kept. {measured}", files.said(form));
            crate::progress::chose(match form {
                Choice::AsItIs => format!("the {kind} drafter as it is"),
                _ => format!("the {kind} drafter in {}", files.said(form)),
            });
            match files.keep(form, &format!("{measured}\n{about}")) {
                Ok(()) => crate::progress::settled(kind),
                Err(error) => tracing::warn!(
                    "{}: {error}: it is kept only until the server stops",
                    files.choice().display()
                ),
            }
            files.drop_held();
            return;
        }
        How::Stopped => {
            tracing::warn!(
                "drafter {kind}: its form is not decided, and the next load measures again: a stop \
                 ended the load"
            );
            return;
        }
        // A reason that says nothing of the drafter keeps nothing: the next load measures again.
        How::Undecided(why, Blame::Other(not)) => {
            tracing::warn!(
                "drafter {kind}: its form is not decided: {why}; loaded with {}, and nothing is \
                 kept, since that says nothing of the drafter ({not}): the next load measures again",
                form.title()
            );
            files.drop_held();
            return;
        }
        // What loaded is kept with the reason, for this setup alone: a load with it that measures
        // again would fail the same way, and it takes minutes. Another setup (a shorter context,
        // other limits) decides for itself.
        How::Undecided(why, Blame::Drafter) => (why, None),
        How::Late(why) => {
            let before = files.held().and_then(|held| held.late).unwrap_or(0);
            (why, Some(before + 1))
        }
    };
    let text = format!("nothing was decided: {why} {measured}\n{about}");
    let last = late.is_some_and(|tries| tries >= TRIES);
    let next = match last {
        true => format!("kept after {TRIES} tries"),
        false => "the first load after the server starts measures again, and so does a load after \
                  that file is deleted"
            .to_owned(),
    };
    let written = files.keep_held(form, late, &text);
    if written.is_ok() && last {
        crate::progress::settled(kind);
    }
    match written {
        Ok(()) => tracing::warn!(
            "drafter {kind}: its form is not decided: {why}; loaded with {}, which later loads with \
             these devices and options take without measuring ({}; {next})",
            form.title(),
            files.held_file().display()
        ),
        Err(e) => tracing::warn!(
            "drafter {kind}: its form is not decided: {why}; loaded with {}, which is kept \
             only until the server stops ({}: {e})",
            form.title(),
            files.held_file().display()
        ),
    }
}

mod away;
mod survey;
#[cfg(test)]
mod tests;
