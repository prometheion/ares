//! The drafters of a load: which file each of them is, the files that are written of it in four and
//! in two bits, and which of those is kept.
//!
//! `--drafters` names a kind (`mtp`, `dflash`) or a file. A kind is the block of the model file, or
//! the model's official drafter, which [`fetch`] brings. Of every drafter two smaller files are
//! written into the models directory (`ares_model::drafters`); the first load of a model with it
//! loads the model with each in turn and counts the drafts that are accepted ([`super::acceptance`]),
//! and the smallest that surely drafts as well as the drafter as it is is kept ([`decide`],
//! [`Measured::is_as_good_as`]: by a margin beyond the spread of its chains). Every load after
//! that takes the kept file without looking further.
//!
//! What a drafter decides is how many drafts are accepted, never what the model says. So a drafter
//! that cannot be had is no failure of a load: the model is loaded without it, and the log says so.
//!
//! **Whether the MTP block of a mixture pays at all** (#184, #192). A mixture's block takes VRAM
//! that the experts' tiers would have, and its windows read experts that may be in no tier: on
//! some devices the model is faster without it. So where the block drafts by default (no
//! `--drafters`; a model the table knows with `Named::mtp_by_default`, or a file of a model the
//! table does not know that carries the block), the first load with a setup (the devices,
//! `--vram`, `--ram`, the split, the context, the sequences and the formats of K and V) measures
//! the model's speed with the block, without it and with it again, as a server drafts
//! ([`acceptance::speed`]). Each measurement with the block is set against the one without
//! ([`acceptance::Speed::pays_against`]: answers surely faster, and prompts and short answers not
//! surely slower, or by at most 5 % where the answers gain at least four times as much). Where
//! both say it pays it drafts, where neither does it is left out, and where they disagree the
//! drift of the machine was larger than what the block changes, and the default stands.
//! The verdict is kept beside the choice of the block's file, a file per setup and build
//! (`<model>-mtp-<source>.<hash of the setup>.pays`, which names the setup); a load with another
//! setup, or another build of Ares, measures once for it. Named, the block is used.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ares_core::units::Bytes;
use ares_gguf::{Gguf, Writer};
use ares_hub::dir::write_whole;
use ares_hub::{Dir, FetchError, Hub, Kept, Named, Single};
use ares_model::drafters::{About, Full, Kind, Level, Work, is_written};
use ares_model::files::fingerprint;

use super::acceptance::Measured;
use super::{LoadError, Loaded, VRAM_HEADROOM, acceptance, refuse};
use crate::models::{Drafting, LeftOut};
use crate::names;
use crate::plan::{DraftDevice, Drafter, LoadOptions, SplitKind};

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

/// What was chosen of the drafters of the models directory `dir` since `since`, a line each:
/// `mtp: q4 kept (Q4: 1.13 drafts of three are right, ...)`.
pub(crate) fn chosen_since(dir: &Dir, since: std::time::SystemTime) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir.root().join(DRAFTERS)) else { return Vec::new() };
    let mut lines = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".choice") else { continue };
        let fresh = entry.metadata().and_then(|found| found.modified()).is_ok_and(|at| at >= since);
        let Ok(text) = fs::read_to_string(entry.path()) else { continue };
        if !fresh {
            continue;
        }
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
    if gguf.architecture() == Some(ares_model::deepseek41::config::ARCHITECTURE)
        && options.drafters.as_ref().is_some_and(|list| !list.is_empty())
    {
        let list = options.drafters.as_ref().expect("checked non-empty");
        let mut dspark = Vec::new();
        for drafter in list {
            match drafter {
                Drafter::Mtp => {
                    return Err(refuse(
                        "--drafters mtp: a deepseek41 model has no MTP block; its drafter is \
                         DSpark, named by its file path",
                    ));
                }
                Drafter::Dflash => {
                    return Err(refuse(
                        "--drafters dflash: Ares knows no official DSpark drafter of a deepseek41 \
                         model; a DSpark file is named by its path",
                    ));
                }
                Drafter::File(path) => {
                    let file = Gguf::open(path)
                        .map_err(|e| refuse(format!("--drafters {}: {e}", path.display())))?;
                    if !ares_model::dspark::is_dspark(&file) {
                        return Err(refuse(format!(
                            "--drafters {}: not a DSpark drafter of a deepseek41 model (a DSpark \
                             file is architecture 'dflash' with dflash.hyper_connection.count)",
                            path.display()
                        )));
                    }
                    dspark.push(Drafter::File(path.clone()));
                }
            }
        }
        if dspark.len() > 1 {
            return Err(refuse("--drafters: one DSpark drafter at most"));
        }
        // The DSpark file is used as it is: no requantization or measurement.
        return Ok((Vec::new(), dspark));
    }
    // A model the table knows drafts with its MTP block by default where the table says so, by
    // name or by a file of its family; a file the table does not know drafts with the block it
    // carries. A mixture's block by default is weighed then (`weigh_block`), and an older block
    // is left out unless `--drafters` names it.
    let block = Full::mtp(gguf).is_some();
    let named = named_of(options, gguf);
    let wants_block = named.map_or(block, |named| named.mtp_by_default);
    let list = match &options.drafters {
        Some(list) => list.clone(),
        None if wants_block && older_by_default(options, gguf).is_none() => vec![Drafter::Mtp],
        None => Vec::new(),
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
    // A layer split has no place for the 27B's block: nothing is fetched or chosen for it, and what is
    // there is left to the load, which says so.
    let dense = gguf.architecture() == Some(ares_model::qwen35::config::ARCHITECTURE);
    let placeless = dense && options.split == Some(SplitKind::Layer);
    let (mut found, mut others) = (Vec::new(), Vec::new());
    for (drafter, kind) in list.into_iter().zip(kinds) {
        let Some(kind) = kind else {
            others.push(drafter);
            continue;
        };
        if placeless && kind == Kind::Mtp {
            match drafter {
                Drafter::Mtp if !block && options.drafters.is_some() => {
                    return Err(refuse(
                        "--drafters mtp: this model file carries no MTP block, and none is fetched for \
                         a layer split, for which it is not built; use a single device or a tensor split",
                    ));
                }
                Drafter::Mtp if !block => {}
                drafter => others.push(drafter),
            }
            continue;
        }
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
    if found.iter().filter(official).any(|wanted| wanted.kind == Kind::Dflash)
        && options.split == Some(SplitKind::Layer)
    {
        return Err(refuse(
            "--drafters dflash: the DFlash drafter is not built for a layer split; use a single \
             device or a tensor split",
        ));
    }
    let there = found.iter().filter_map(Wanted::as_it_is).chain(others).collect();
    let promised = found.iter().any(|wanted| official(&wanted));
    // The load's check below reads only the drafters that are there, and lets a promised one
    // stand for the one it fetches: what `--draft-device` asks of an official drafter is said
    // here, as the load would say it once the drafter is there.
    if mixture(gguf) && promised && options.draft_device.is_some() {
        let promised_mtp = found.iter().filter(official).any(|wanted| wanted.kind == Kind::Mtp);
        if matches!(options.draft_device, Some(DraftDevice::Own(..))) && promised_mtp {
            return Err(refuse(super::qwen4exp::MTP_AWAY));
        }
        if !found.iter().any(|wanted| wanted.kind == Kind::Dflash) {
            return Err(refuse(super::qwen4exp::NO_DFLASH));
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

/// What was kept of a drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice {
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
                fingerprint(&file)[..12].to_owned()
            }
        };
        Ok(Self {
            dir: dir.root().join(DRAFTERS),
            stem: format!("{model}-{}-{source}", wanted.kind.name()),
            kind: wanted.kind,
            about: About { model, source },
            setup: setup(options),
        })
    }

    fn level(&self, level: Level) -> PathBuf {
        self.dir.join(format!("{}-{}.gguf", self.stem, level.name()))
    }

    fn choice(&self) -> PathBuf {
        self.dir.join(format!("{}.choice", self.stem))
    }

    /// Where the verdict on whether the drafter pays at all on `setup` is kept: a file per setup,
    /// named by a hash of it (FNV-1a), so that loads with other devices or options keep theirs.
    fn pays_file(&self, setup: &str) -> PathBuf {
        self.by_setup(setup, "pays")
    }

    /// A file of `setup`, named by a hash of it (FNV-1a), with the extension `what`.
    fn by_setup(&self, setup: &str, what: &str) -> PathBuf {
        let hash = setup.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        self.dir.join(format!("{}.{hash:016x}.{what}", self.stem))
    }

    /// Where what loaded without a decision is kept for the setup of this load: it says nothing of
    /// another context, other devices or other limits, which decide for themselves.
    fn held_file(&self) -> PathBuf {
        self.by_setup(&self.setup, "held")
    }

    /// What loaded without a decision with the setup of this load, by the encoders of this build,
    /// where it is there.
    fn held(&self) -> Option<Choice> {
        let text = fs::read_to_string(self.held_file()).ok()?;
        let mut lines = text.lines();
        let choice = Choice::of(lines.next()?.trim())?;
        let ours = lines.next()? == format!("setup {}", self.setup)
            && lines.next()? == format!("encoder {}", self.kind.encoder());
        let there = match choice {
            Choice::Level(level) => self.has(level),
            Choice::AsItIs | Choice::Without => true,
        };
        (ours && there).then_some(choice)
    }

    /// Keeps `choice` for the setup of this load alone, with why nothing was decided. Nothing is
    /// removed: another setup may decide, and a download is not fetched again.
    /// Kept now, it counts as tried in this process: the next server start tries it again.
    fn keep_held(&self, choice: Choice, why: &str) -> std::io::Result<()> {
        let text = format!(
            "{}\nsetup {}\nencoder {}\n{why}\n",
            choice.name(),
            self.setup,
            self.kind.encoder()
        );
        write_whole(&self.held_file(), text.as_bytes())?;
        self.mark_retried();
        Ok(())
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
        match fs::remove_file(&path) {
            Ok(()) => tracing::info!(
                "the drafter loads with these devices and options now: {} is removed",
                path.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!("{}: {error}", path.display()),
        }
    }

    /// The verdict kept for `setup`: whether the model drafts with it there.
    fn paid(&self, setup: &str) -> Option<bool> {
        let text = fs::read_to_string(self.pays_file(setup)).ok()?;
        let mut lines = text.lines();
        let verdict = lines.next()?;
        (lines.next()? == format!("setup {setup}")).then_some(verdict == "drafts")
    }

    fn keep_paid(&self, pays: bool, setup: &str, why: &str) -> std::io::Result<()> {
        let verdict = if pays { "drafts" } else { "none" };
        let text = format!(
            "{verdict}\nsetup {setup}\n{why}\nmodel {}, measured by ares {}. Without this file Ares \
             measures again.\n",
            self.about.model,
            env!("CARGO_PKG_VERSION")
        );
        write_whole(&self.pays_file(setup), text.as_bytes())
    }

    /// Whether the file of `level` is there, as this build writes it.
    fn has(&self, level: Level) -> bool {
        Gguf::open(self.level(level))
            .is_ok_and(|file| is_written(&file, self.kind, level, &self.about))
    }

    /// What was chosen by the encoders of this build. Its file may be gone: made again it is the same.
    fn chosen(&self) -> Option<Choice> {
        let text = fs::read_to_string(self.choice()).ok()?;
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
        write_whole(&self.choice(), text.as_bytes())?;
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

/// A load of a drafter that may be kept.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Candidate {
    choice: Choice,
    drafter: Drafter,
    bytes: u64,
}

impl Candidate {
    fn title(&self) -> &'static str {
        match self.choice {
            Choice::AsItIs => "the drafter as it is",
            Choice::Level(Level::Q4) => "Q4",
            Choice::Level(Level::Q2) => "Q2",
            Choice::Without => "the model without it",
        }
    }
}

/// What a load does about one drafter.
#[derive(Debug, Clone, PartialEq)]
enum State {
    /// This is the one, and nothing is to be chosen.
    Settled(Drafter),
    /// One of these is chosen, of which the first is what the others are held against.
    Open(Vec<Candidate>),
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

/// What is done about `wanted` in a load of the model of `gguf`. With [`Mode::Decide`] what is to be
/// chosen from is written, where it is not there, and a verdict held for this setup is tried again
/// once per server start: its files go to `retrying`.
fn state(
    options: &LoadOptions,
    gguf: &Gguf,
    wanted: &Wanted,
    mode: Mode,
    stop: &AtomicBool,
    retrying: &mut Vec<Files>,
) -> Result<State, LoadError> {
    let as_it_is = wanted.as_it_is().map(State::Settled);
    let unkept = |why: String, as_it_is: Option<State>| {
        tracing::warn!("drafter {}: {why}", wanted.kind.name());
        as_it_is.unwrap_or(State::Missing(why))
    };
    let dir = match names::dir(options) {
        Ok(dir) => dir,
        Err(LoadError::Options(why)) if as_it_is.is_some() && mode == Mode::Decide => {
            return Ok(unkept(format!("it is used as it is: {why}"), as_it_is));
        }
        Err(_) if as_it_is.is_some() => return Ok(as_it_is.expect("just looked")),
        Err(error) => return Err(error),
    };
    let files = Files::of(&dir, gguf, wanted, options)?;
    // What was decided, else what loaded without a decision with this setup, which is tried again
    // at the first load after the server starts: what held it may have been the machine's (#302).
    let kept = files.kept();
    let held = match kept.is_none().then(|| files.held()).flatten() {
        Some(choice) if mode == Mode::Decide && !files.retried() => {
            tracing::info!(
                "drafter {}: the verdict \"{}\" held for these devices and options is tried again, \
                 once per server start ({})",
                wanted.kind.name(),
                choice.name(),
                files.held_file().display()
            );
            retrying.push(files.clone());
            None
        }
        held => held,
    };
    match kept.or(held) {
        Some(Choice::Level(level)) => {
            return Ok(State::Settled(Drafter::File(files.level(level))));
        }
        Some(Choice::AsItIs) if as_it_is.is_some() => {
            return Ok(as_it_is.expect("just looked"));
        }
        Some(Choice::Without) => {
            return Ok(State::Missing(format!(
                "no form of it loaded with these devices and options, and the model did without \
                 it ({}; the first load after the server starts tries it again, and so does a \
                 load after that file is deleted)",
                files.held_file().display()
            )));
        }
        _ => {}
    }
    let candidate = |level: Level| Candidate {
        choice: Choice::Level(level),
        drafter: Drafter::File(files.level(level)),
        bytes: fs::metadata(files.level(level)).map_or(0, |file| file.len()),
    };
    let Origin::Official(single) = &wanted.origin else {
        if mode == Mode::UseKept {
            return Ok(as_it_is.expect("a drafter that is there"));
        }
        let source = open_source(wanted, gguf)?;
        let Some(full) = Full::of(&source) else {
            return Ok(as_it_is.expect("a drafter that is there"));
        };
        let levels = files.levels(&full, false);
        if levels.is_empty() {
            return Ok(as_it_is.expect("a drafter that is there"));
        }
        let missing = levels.iter().filter(|level| !files.has(**level));
        let need = missing.map(|level| full.bytes_at(*level)).sum();
        let made = ares_hub::fetch::has_room(&dir, need)
            .map_err(|e| e.to_string())
            .and_then(|()| make(&full, &files, &levels, &wanted.title(), work(stop, false)));
        if let Err(why) = made {
            return Ok(unkept(
                format!("it is used as it is, since no smaller file of it is kept: {why}"),
                as_it_is,
            ));
        }
        if let Some(Choice::Level(level)) = files.kept() {
            return Ok(State::Settled(Drafter::File(files.level(level))));
        }
        let drafter = wanted.as_it_is().expect("a drafter that is there");
        let baseline = Candidate { choice: Choice::AsItIs, drafter, bytes: full.bytes() };
        let smaller = levels.iter().rev().map(|level| candidate(*level));
        return Ok(State::Open(std::iter::once(baseline).chain(smaller).collect()));
    };
    // Q4 is to a download what the drafter as it is is to one that was there.
    if files.has(Level::Q4) {
        return Ok(match mode == Mode::Decide && files.has(Level::Q2) {
            true => State::Open(vec![candidate(Level::Q4), candidate(Level::Q2)]),
            false => State::Settled(Drafter::File(files.level(Level::Q4))),
        });
    }
    let place = dir.below(DOWNLOADS).path(&single.source, &single.file);
    Ok(State::Missing(format!(
        "{} is not there. Without the network, place the file by hand as {}",
        wanted.title(),
        place.display()
    )))
}

/// The drafters of `options` (a model whose files are there) that are fetched, with their files,
/// where nothing of them is kept.
fn to_fetch(
    dir: &Dir,
    options: &LoadOptions,
    gguf: &Gguf,
) -> Result<Vec<(Wanted, &'static Single, Files)>, LoadError> {
    let mut missing = Vec::new();
    for wanted in wanted(options, gguf)?.0 {
        let Origin::Official(single) = wanted.origin else { continue };
        let files = Files::of(dir, gguf, &wanted, options)?;
        let there = files.has(Level::Q4) && files.has(Level::Q2);
        if files.kept().is_none_or(|choice| choice == Choice::AsItIs) && !there {
            missing.push((wanted, single, files));
        }
    }
    Ok(missing)
}

/// What of the drafters of `options` is still to be fetched, in words; `None` where nothing is, and
/// where that cannot be said (which the load then does). Looks at the disk alone.
pub(super) fn missing(options: &LoadOptions) -> Option<String> {
    let options = names::resolve(options).ok()?;
    let gguf = options.open_model().ok()?;
    let missing = to_fetch(&names::dir(&options).ok()?, &options, &gguf).ok()?;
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
/// the log says why; only one that the drive has no room for is.
pub(super) fn fetch(hub: &Hub, options: &LoadOptions, stop: &AtomicBool) -> Result<(), LoadError> {
    if options.drafters.as_ref().is_some_and(Vec::is_empty) {
        return Ok(());
    }
    let gguf = super::open(options)?;
    let official = |wanted: &Wanted| matches!(wanted.origin, Origin::Official(_));
    if !wanted(options, &gguf)?.0.iter().any(official) {
        return Ok(());
    }
    fetch_into(hub, &names::dir(options)?, options, &gguf, stop)
}

fn fetch_into(
    hub: &Hub,
    dir: &Dir,
    options: &LoadOptions,
    gguf: &Gguf,
    stop: &AtomicBool,
) -> Result<(), LoadError> {
    let missing = to_fetch(dir, options, gguf)?;
    if missing.is_empty() {
        return Ok(());
    }
    check(gguf, options)?;
    for (wanted, single, files) in missing {
        match get(hub, dir, &wanted, single, &files, stop) {
            Ok(()) => {}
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
                tracing::error!("drafter {}: {why}", wanted.kind.name());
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
             bits into {}, and the download is removed then",
            wanted.kind.name(),
            file.path,
            Bytes(file.bytes),
            source.repository,
            source.revision,
            downloads.root().display(),
            files.dir.display(),
        );
    }
    // Optional: without the network the model loads without it, and is not held back by a part
    // an earlier start left.
    let hub = hub.optional();
    super::fetch::get(&hub, &downloads, source, std::slice::from_ref(file), stop).map_err(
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

/// What a load does about its drafters.
#[derive(Debug)]
struct Plan {
    /// The options, without those of drafting where nothing drafts.
    options: LoadOptions,
    settled: Vec<Drafter>,
    open: Vec<(Wanted, Files, Vec<Candidate>)>,
    /// The MTP block of a mixture that drafts by default, whose speed is to be measured against
    /// the model without it: its files and the setup ([`setup`]).
    weigh: Option<(Files, String)>,
    /// The DFlash drafter of a mixture whose load leaves a device unused, whose device is to be
    /// measured ([`away::weigh`]): its files, the setup and the device.
    weigh_device: Option<(Files, String, away::Device)>,
    /// The drafters whose verdict held for this setup is tried again ([`state`]), and whether each
    /// is settled (loaded as it is, with no choice): its verdict goes once it loads.
    retried: Vec<(Files, bool)>,
    /// What is left out of the load before it begins, and why.
    left_out: Vec<LeftOut>,
    /// Nothing is chosen: the drafters (`settled`) are left to the load as the options name them
    /// (the 27B's block under a layer split, a file of no kind known here), which loads once and
    /// refuses what it refuses.
    as_is: bool,
}

/// The way [`weigh_block`] measures and judges ([`acceptance::Speed::pays_against`]): a verdict
/// measured or judged another way is measured again. 3: a small sure cost of prompts may pay
/// against a large gain of answers (`acceptance::COST`, 2026-12-09).
const WEIGH: u32 = 3;

/// Whether the model of `gguf` is a mixture of experts, by its metadata: its layers route among
/// experts (`<architecture>.expert_count`).
fn mixture(gguf: &Gguf) -> bool {
    let count = gguf.architecture().and_then(|arch| gguf.u64(&format!("{arch}.expert_count")));
    count.is_some_and(|count| count > 0)
}

/// What a verdict on a drafter's speed holds for: the build of Ares and the way it measures
/// ([`WEIGH`]), the devices and what of their memory the load may take, the split, the context,
/// the sequences, the formats of K and V and of the indexer's pooled keys (the one served: a
/// verdict measured with f32 keys does not stand for f16, which spares VRAM and decode time), and
/// `--mtp-window` where it is on (named only then, so that the verdicts of before it stand).
fn setup(options: &LoadOptions) -> String {
    format!(
        "ares {} weigh {WEIGH} devices {:?} split {:?} shares {:?} ram {:?} vram {} context {:?} \
         parallel {:?} kv {:?} keys {:?} window {:?} vocabulary {:?}{}",
        env!("CARGO_PKG_VERSION"),
        options.devices,
        options.split,
        options.shares,
        options.ram,
        super::vram::cap_said(),
        options.context,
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

/// The plan of a load with `options`, whose model file is there; `None` where nothing drafts.
fn plan(options: &LoadOptions, mode: Mode, stop: &AtomicBool) -> Result<Option<Plan>, LoadError> {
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
    let (found, others) = wanted(options, &gguf)?;
    if found.is_empty() && older.is_none() {
        // Nothing to choose: what is left to the load is loaded as it is, and drafts.
        return Ok((!others.is_empty()).then(|| Plan {
            options: options.clone(),
            settled: others,
            open: Vec::new(),
            weigh: None,
            weigh_device: None,
            retried: Vec::new(),
            left_out: Vec::new(),
            as_is: true,
        }));
    }
    // Nothing drafts where the older block is left out: what the load is asked is checked by
    // the load, without the options of drafting.
    if mode == Mode::Decide && !found.is_empty() {
        check(&gguf, options)?;
    }
    let mut plan = Plan {
        options: options.clone(),
        settled: others,
        open: Vec::new(),
        weigh: None,
        weigh_device: None,
        retried: Vec::new(),
        left_out: Vec::new(),
        as_is: false,
    };
    let named = options.drafters.is_some();
    if older.is_some() {
        let why = "the model file's MTP block is the older one, which drafts only when named";
        plan.left_out.push(LeftOut { name: "mtp".to_owned(), why: why.to_owned(), named: false });
    }
    let mut left_out = older.is_some();
    let mut dflash_left_out = false;
    let mixture = mixture(&gguf);
    for wanted in found {
        // The block of a mixture by default: kept or measured for this setup.
        if mixture && wanted.kind == Kind::Mtp && options.drafters.is_none() {
            let setup = setup(options);
            let files =
                names::dir(options).and_then(|dir| Files::of(&dir, &gguf, &wanted, options));
            match files.as_ref().ok().and_then(|files| files.paid(&setup)) {
                Some(false) => {
                    let why = format!(
                        "the first load with these devices and options measured the model slower \
                         with it ({})",
                        files
                            .as_ref()
                            .map(|f| f.pays_file(&setup).display().to_string())
                            .unwrap_or_default()
                    );
                    tracing::info!("drafter mtp: the model is loaded without its MTP block: {why}");
                    plan.left_out.push(LeftOut { name: "mtp".to_owned(), why, named: false });
                    left_out = true;
                    continue;
                }
                Some(true) => {}
                None if mode == Mode::Decide => plan.weigh = files.ok().map(|files| (files, setup)),
                None => {}
            }
        }
        // The DFlash drafter of a mixture where the load leaves a device unused: its device as
        // kept for this setup, or measured.
        if mixture
            && wanted.kind == Kind::Dflash
            && options.draft_device.is_none()
            && let Some(device) = away::free_device(options)
        {
            device_of_dflash(options, &gguf, &wanted, device, mode, &mut plan);
        }
        if let Some(said) = older_block(options, &gguf, &wanted) {
            tracing::warn!("{said}");
        }
        let mut retrying = Vec::new();
        let state = state(options, &gguf, &wanted, mode, stop, &mut retrying)?;
        let settled = matches!(state, State::Settled(_));
        plan.retried.extend(retrying.into_iter().map(|files| (files, settled)));
        match state {
            State::Settled(drafter) => plan.settled.push(drafter),
            State::Open(candidates) => {
                let files = Files::of(&names::dir(options)?, &gguf, &wanted, options)?;
                plan.open.push((wanted, files, candidates));
            }
            State::Missing(why) => {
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
                left_out = true;
                dflash_left_out |= wanted.kind == Kind::Dflash;
            }
        }
    }
    if mode == Mode::Decide && stop.load(Ordering::Acquire) {
        return Err(refuse("stopped before the model was loaded"));
    }
    // The DFlash drafter's device is no mistake of the operator's where the load leaves the
    // drafter out (a verdict kept for this setup, a fetch that failed).
    if dflash_left_out && plan.options.draft_device.take().is_some() {
        tracing::warn!("--draft-device is left out of this load, which has no DFlash drafter");
    }
    if left_out && plan.settled.is_empty() && plan.open.is_empty() {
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
    Ok(Some(plan))
}

/// The device of the DFlash drafter `wanted` of a mixture whose load with `options` leaves the
/// device `(backend, ordinal)` unused: the verdict kept for this setup goes into the plan's
/// options, or the plan measures it ([`away::weigh`]).
fn device_of_dflash(
    options: &LoadOptions,
    gguf: &Gguf,
    wanted: &Wanted,
    (backend, ordinal): away::Device,
    mode: Mode,
    plan: &mut Plan,
) {
    let setup = setup(options);
    let Ok(files) = names::dir(options).and_then(|dir| Files::of(&dir, gguf, wanted, options))
    else {
        return;
    };
    match away::kept(&files, &setup, backend) {
        Some(Some(device)) if device == ordinal => {
            tracing::info!(
                "drafter dflash: it runs on {}, a device the model does not use, as the first load \
                 with these devices and options measured ({})",
                backend.device_name(device),
                away::verdict_path(&files, &setup, backend).display()
            );
            plan.options.draft_device = Some(DraftDevice::Own(device, None));
        }
        Some(None) => tracing::info!(
            "drafter dflash: it stays beside the model's head, as the first load with these devices \
             and options found ({}); --draft-device {} puts it on the device the model does not use",
            away::verdict_path(&files, &setup, backend).display(),
            backend.device_name(ordinal)
        ),
        _ if mode == Mode::Decide => plan.weigh_device = Some((files, setup, (backend, ordinal))),
        _ => {}
    }
}

/// Loads a model with each of its drafters as chosen before, or chosen now; `one` loads it as its
/// options say, and `rooms` reads what its devices hold ([`super::vram::rooms`]), against which a
/// failed load is blamed ([`Blame`]). The model says what it drafts with and what was left out
/// ([`Loaded::drafting`]); where `--drafters` names a drafter that is left out, every load warns.
pub(super) fn load(
    options: &LoadOptions,
    mode: Mode,
    stop: &AtomicBool,
    rooms: &dyn Fn(&LoadOptions) -> Option<Rooms>,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let named = options.drafters.as_ref().is_some_and(|list| !list.is_empty());
    let asked = options;
    let Some(Plan {
        options,
        mut settled,
        open,
        weigh,
        weigh_device,
        retried,
        mut left_out,
        as_is,
    }) = plan(options, mode, stop)?
    else {
        return one(options);
    };
    if as_is {
        let active = settled.iter().map(name_of).collect();
        return Ok(one(&options)?.with_drafting(Drafting { active, left_out }));
    }
    // What the last load took: the measurement of the drafter's device sets as much aside.
    let last = Cell::new(Duration::ZERO);
    let one = &mut |options: &LoadOptions| {
        let begun = Instant::now();
        let loaded = one(options);
        last.set(begun.elapsed());
        loaded
    };
    let drafts = !settled.is_empty() || !open.is_empty();
    let mut unloadable = Vec::new();
    let loaded = load_drafters(&options, &mut settled, open, stop, rooms, &mut unloadable, one)
        .and_then(|loaded| match weigh {
            Some((files, setup)) if !settled.is_empty() => {
                weigh_block(loaded, &options, &settled, &files, &setup, stop, one)
            }
            _ => Ok((loaded, None)),
        })
        .and_then(|(loaded, out)| match weigh_device {
            Some((files, setup, device))
                if out.is_none() && settled.iter().any(|d| name_of(d) == Kind::Dflash.name()) =>
            {
                let with = with(&options, settled.clone());
                let place = away::Place { device, files: &files, setup: &setup, load: last.get() };
                away::weigh(loaded, &with, &place, stop, one).map(|l| (l, out))
            }
            _ => Ok((loaded, out)),
        });
    let (loaded, active) = match loaded {
        // Another model of this server makes room, and a stop loads nothing.
        Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why)),
        Err(error) if drafts && !stop.load(Ordering::Acquire) => {
            // A drafter on a device of its own is loaded beside the head before the model goes
            // without it: that device may have lost room to another program since its verdict,
            // and what failed there says nothing of the drafter beside the head.
            if let Some(DraftDevice::Own(device, named)) = options.draft_device {
                // The backend where the options name it; the load's default is not probed again.
                let name = named
                    .or(options.device_backend)
                    .or(options.backend)
                    .map_or_else(|| format!("device {device}"), |b| b.device_name(device));
                tracing::warn!(
                    "drafter dflash: the load with it on {name}, a device of its own, failed, so \
                     it is loaded beside the model's head: {error}"
                );
                let beside = LoadOptions { draft_device: Some(DraftDevice::Head), ..asked.clone() };
                return load(&beside, mode, stop, rooms, one);
            }
            // A drafter is never the reason a model is not served.
            tracing::warn!(
                "the model is loaded without its drafters, since the load with them failed: {error}"
            );
            let plain = one(&plain(&options))?;
            // Only now can it be the drafter's: the model loads without it with this setup. Its
            // verdict is kept where the failure is its own (#302).
            for Unloadable { files, kind, why, blame } in unloadable {
                left_out.push(LeftOut { name: kind.name().to_owned(), why: why.clone(), named });
                if let Blame::Other(not) = blame {
                    tracing::warn!(
                        "drafter {}: no form of it loaded, and nothing is kept, since that says \
                         nothing of the drafter: {not}; the next load tries it again",
                        kind.name()
                    );
                    continue;
                }
                match files.keep_held(Choice::Without, &why) {
                    Ok(()) => tracing::warn!(
                        "no form of the drafter loads with these devices and options, and later \
                         loads with them leave it out ({}; the first load after the server starts \
                         tries it again, and so does a load after that file is deleted)",
                        files.held_file().display()
                    ),
                    Err(e) => tracing::warn!(
                        "{}: {e}: the next load tries again",
                        files.held_file().display()
                    ),
                }
            }
            let why = format!("the load with it failed: {error}");
            left_out.extend(settled.iter().map(|drafter| LeftOut {
                name: name_of(drafter),
                why: why.clone(),
                named,
            }));
            (plain, Vec::new())
        }
        Err(error) => return Err(error),
        Ok((loaded, weighed_out)) => {
            // A verdict tried again whose drafter loaded as it is goes; one that was chosen again
            // went with the choice ([`choose`]).
            for (files, _) in retried.iter().filter(|(_, settled)| *settled) {
                files.drop_held();
            }
            match weighed_out {
                Some(why) => {
                    left_out.extend(settled.iter().map(|drafter| LeftOut {
                        name: name_of(drafter),
                        why: why.clone(),
                        named: false,
                    }));
                    (loaded, Vec::new())
                }
                None => (loaded, settled.iter().map(name_of).collect()),
            }
        }
    };
    for (files, _) in &retried {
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

/// A drafter as `/props` names it: its kind, or the file of one whose kind is not known.
fn name_of(drafter: &Drafter) -> String {
    match drafter {
        Drafter::Mtp => Kind::Mtp.name().to_owned(),
        Drafter::Dflash => Kind::Dflash.name().to_owned(),
        Drafter::File(path) => Gguf::open(path)
            .ok()
            .and_then(|file| {
                if ares_model::dspark::is_dspark(&file) {
                    Some("dflash".to_owned())
                } else {
                    Full::of(&file).map(|full| full.kind().name().to_owned())
                }
            })
            .unwrap_or_else(|| path.display().to_string()),
    }
}

/// `options` without a drafter, and without the options of drafting.
fn plain(options: &LoadOptions) -> LoadOptions {
    LoadOptions {
        drafters: Some(Vec::new()),
        window: None,
        draft_vocabulary: None,
        draft_device: None,
        ..options.clone()
    }
}

/// Measures the model `loaded` with its drafters `settled` (the MTP block of a mixture, by
/// default), then without them, then with them again, keeps the verdict for `setup` beside the
/// block's files, and returns the model as it is faster: without the block only where both
/// measurements with it say it does not surely pay; where they disagree, the default (the block)
/// stands. With the model comes why it is without the block, where it is.
fn weigh_block(
    loaded: Loaded,
    options: &LoadOptions,
    settled: &[Drafter],
    files: &Files,
    setup: &str,
    stop: &AtomicBool,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<(Loaded, Option<String>), LoadError> {
    tracing::info!(
        "drafter mtp: whether the MTP block pays on these devices is measured, at the first load \
         with them and these options alone: the model answers and reads with it, without it and \
         with it again (three loads)"
    );
    let begun = Instant::now();
    let (loaded, first) = speed_of(loaded, stop)?;
    let Some(first) = first else { return Ok((loaded, None)) };
    loaded.unload();
    let plain_options = plain(options);
    let (plain, without) = speed_of(one(&plain_options)?, stop)?;
    let stopped = || Some("a stop ended the measurement of whether it pays".to_owned());
    let Some(without) = without else { return Ok((plain, stopped())) };
    plain.unload();
    let (again, second) = speed_of(one(&with(options, settled.to_vec()))?, stop)?;
    let Some(second) = second else { return Ok((again, None)) };
    let (pays, said) = weigh_verdict(&first, &without, &second);
    let said = format!("{said}; measured in {:.0} s", begun.elapsed().as_secs_f64());
    if pays {
        tracing::info!("drafter mtp: the MTP block drafts ({said})");
    } else {
        tracing::warn!(
            "drafter mtp: the model is loaded without its MTP block, which does not surely pay on \
             these devices ({said})"
        );
    }
    if let Err(error) = files.keep_paid(pays, setup, &said) {
        tracing::warn!(
            "{}: {error}: the next load measures again",
            files.pays_file(setup).display()
        );
    }
    if pays {
        return Ok((again, None));
    }
    again.unload();
    Ok((one(&plain_options)?, Some(format!("it does not surely pay on these devices ({said})"))))
}

/// The speed of `loaded` ([`acceptance::speed`]). Where that fails the model is unloaded before the
/// error is returned: the load that follows (the model without its drafters) finds its memory
/// given back, the expert slots freed on other threads included, which a drop does not wait for.
fn speed_of(
    loaded: Loaded,
    stop: &AtomicBool,
) -> Result<(Loaded, Option<acceptance::Speed>), LoadError> {
    match acceptance::speed(&loaded, stop) {
        Ok(speed) => Ok((loaded, speed)),
        Err(error) => {
            loaded.unload();
            Err(error)
        }
    }
}

/// The verdict of [`weigh_block`] on the block measured as `first`, then `second`, around the
/// model without it, `without`: whether it drafts, with the numbers in words.
fn weigh_verdict(
    first: &acceptance::Speed,
    without: &acceptance::Speed,
    second: &acceptance::Speed,
) -> (bool, String) {
    let (before, said_before) = first.pays_against(without);
    let (after, said_after) = second.pays_against(without);
    let (pays, verdict) = match (before, after) {
        (true, true) => (true, "it pays in both"),
        (false, false) => (false, "it does not surely pay in either"),
        // The machine drifted more between the loads than the block changes: the default stands.
        _ => (true, "the two disagree, so the default stands"),
    };
    (pays, format!("{verdict}: first {said_before}; again {said_after}"))
}

/// A drafter of which no form loads ([`choose`]): its files, why, and whose failure it is.
#[derive(Debug)]
struct Unloadable {
    files: Files,
    kind: Kind,
    why: String,
    blame: Blame,
}

/// Loads a model with each of its drafters as chosen before, or chosen now (`open`), which join
/// `settled`; a drafter of which no form loads goes to `unloadable` with why ([`choose`]).
fn load_drafters(
    options: &LoadOptions,
    settled: &mut Vec<Drafter>,
    open: Vec<(Wanted, Files, Vec<Candidate>)>,
    stop: &AtomicBool,
    rooms: &dyn Fn(&LoadOptions) -> Option<Rooms>,
    unloadable: &mut Vec<Unloadable>,
    one: &mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
) -> Result<Loaded, LoadError> {
    let options = options.clone();
    let mut loaded: Option<(Loaded, Drafter)> = None;
    for (wanted, files, candidates) in open {
        if let Some((before, _)) = loaded.take() {
            before.unload();
        }
        let kind = wanted.kind;
        let mut trial =
            Real { options: &options, kind, stop, one: &mut *one, texts: None, rooms, last: None };
        let found = choose(&wanted, &files, &candidates, &mut trial, unloadable)?;
        settled.push(found.1.clone());
        loaded = Some(found);
    }
    match loaded {
        // It is loaded with all of its drafters.
        Some((loaded, drafter)) if *settled == [drafter.clone()] => Ok(loaded),
        before => {
            if let Some((before, _)) = before {
                before.unload();
            }
            one(&with(&options, settled.clone()))
        }
    }
}

/// Chooses one of `candidates` by `trial`, keeps it, and says so; returns what is loaded and the
/// drafter it is loaded with. What loaded without a decision is kept for this setup alone
/// ([`Files::keep_held`]) where why is the drafter's own ([`Blame`]); else the verdict held for the
/// setup goes, since the drafter loaded. Where no form of it loads, its files go to `unloadable`
/// with why, and the error is returned: whether that is the drafter's is known only once the model
/// loads without it ([`load`]).
fn choose<T: Trial>(
    wanted: &Wanted,
    files: &Files,
    candidates: &[Candidate],
    trial: &mut T,
    unloadable: &mut Vec<Unloadable>,
) -> Result<(T::Loaded, Drafter), LoadError> {
    let kind = wanted.kind.name();
    tracing::info!(
        "drafter {kind}: {} is loaded and measured with {}, to choose what is kept: {} loads at most, \
         at this first load alone",
        wanted.title(),
        super::join(candidates.iter().map(|c| format!("{} ({})", c.title(), Bytes(c.bytes))), ", "),
        candidates.len() + 1,
    );
    let begun = Instant::now();
    let outcome = match decide(candidates, trial)? {
        Decided::Outcome(outcome) => outcome,
        Decided::NoForm(error, blame) => {
            if !trial.stopped() {
                let why = format!(
                    "no form of it loads: {error}\nmodel {} and drafter {}, by ares {}. Without \
                     this file Ares tries again.",
                    files.about.model,
                    files.about.source,
                    env!("CARGO_PKG_VERSION")
                );
                unloadable.push(Unloadable { files: files.clone(), kind: wanted.kind, why, blame });
            }
            return Err(error);
        }
    };
    let chosen = &candidates[outcome.loaded_with];
    let seconds = begun.elapsed().as_secs_f64();
    if let Some((why, blame)) = &outcome.undecided {
        if outcome.stopped {
            tracing::warn!(
                "drafter {kind}: nothing is decided, and the next load measures again: {why}; \
                 loaded with {}",
                chosen.title()
            );
            return Ok((outcome.loaded, chosen.drafter.clone()));
        }
        // A reason that says nothing of the drafter keeps nothing: the next load measures again.
        if let Blame::Other(not) = blame {
            tracing::warn!(
                "drafter {kind}: nothing is decided: {why}; loaded with {}, and nothing is kept, \
                 since that says nothing of the drafter ({not}): the next load measures again",
                chosen.title()
            );
            files.drop_held();
            return Ok((outcome.loaded, chosen.drafter.clone()));
        }
        // What loaded is kept with the reason, for this setup alone: a load with it that measures
        // again would fail the same way, and it takes minutes. Another setup (a shorter context,
        // other limits) decides for itself.
        let text = format!(
            "nothing was decided: {why}\nmodel {} and drafter {}, by ares {}. Without this file \
             Ares measures again.",
            files.about.model,
            files.about.source,
            env!("CARGO_PKG_VERSION")
        );
        match files.keep_held(chosen.choice, &text) {
            Ok(()) => tracing::warn!(
                "drafter {kind}: nothing is decided: {why}; loaded with {}, which later loads with \
                 these devices and options take without measuring ({}; the first load after the \
                 server starts measures again, and so does a load after that file is deleted)",
                chosen.title(),
                files.held_file().display()
            ),
            Err(e) => tracing::warn!(
                "drafter {kind}: nothing is decided: {why}; loaded with {}, and the next load \
                 measures again ({}: {e})",
                chosen.title(),
                files.held_file().display()
            ),
        }
        return Ok((outcome.loaded, chosen.drafter.clone()));
    }
    let measured = super::join(
        outcome.measured.iter().map(|(at, measured)| {
            format!("{}: {measured} ({})", candidates[*at].title(), Bytes(candidates[*at].bytes))
        }),
        "; ",
    );
    tracing::info!(
        "drafter {kind}: {} is kept ({}), chosen in {seconds:.1} s. {measured}",
        chosen.title(),
        Bytes(chosen.bytes),
    );
    let why = format!(
        "{measured}\nmodel {} and drafter {}, measured by ares {}. Without this file Ares measures \
         again.",
        files.about.model,
        files.about.source,
        env!("CARGO_PKG_VERSION")
    );
    if let Err(error) = files.keep(chosen.choice, &why) {
        tracing::warn!("{}: {error}: the next load measures again", files.choice().display());
    }
    files.drop_held();
    Ok((outcome.loaded, chosen.drafter.clone()))
}

/// What [`decide`] needs of a model: that it is loaded with a drafter, measured and unloaded.
pub(super) trait Trial {
    type Loaded;

    fn load(&mut self, candidate: &Candidate) -> Result<Self::Loaded, LoadError>;

    /// What the drafter it is loaded with gets right; `None` when a stop ended it.
    fn measure(&mut self, loaded: &Self::Loaded) -> Result<Option<Measured>, LoadError>;

    fn unload(&mut self, loaded: Self::Loaded);

    /// Whose the failure of the load just before is ([`Blame`]). Without what the devices held
    /// around it, the drafter's.
    fn blame(&mut self) -> Blame {
        blame_of(None, None)
    }

    /// Whether a stop ended it: what it left is no result.
    fn stopped(&self) -> bool {
        false
    }
}

/// How [`decide`] ended: with a model loaded, or with no form of the drafter that loads (the error
/// of the baseline's load, and whose it is).
enum Decided<L> {
    Outcome(Outcome<L>),
    NoForm(LoadError, Blame),
}

/// How a choice ended: what is loaded, with which of the candidates, what was measured of which, and
/// why nothing was decided where nothing was.
struct Outcome<L> {
    loaded: L,
    loaded_with: usize,
    measured: Vec<(usize, Measured)>,
    /// Why nothing was decided, and whose that is.
    undecided: Option<(String, Blame)>,
    /// A stop ended it, which says nothing of the drafter.
    stopped: bool,
}

/// Chooses among `candidates` the first that drafts as well as the first of all, the baseline: it is
/// loaded and measured, then each of the others in turn until one is as good. Where none is it is the
/// baseline, which is loaded again. A baseline that does not load, a candidate that does not load and
/// a stop leave it undecided. An error is returned only where a load fails after a form of it
/// loaded (the baseline again), which says nothing of whether it fits.
fn decide<T: Trial>(
    candidates: &[Candidate],
    trial: &mut T,
) -> Result<Decided<T::Loaded>, LoadError> {
    let undecided = |loaded, loaded_with, measured, why: String, blame: Blame| Outcome {
        loaded,
        loaded_with,
        measured,
        undecided: Some((why, blame)),
        stopped: false,
    };
    let stopped = |loaded, loaded_with, measured| Outcome {
        stopped: true,
        ..undecided(loaded, loaded_with, measured, "it was stopped".to_owned(), Blame::Drafter)
    };
    // A measurement that fails says nothing of the drafter: the chat template, an engine that ended.
    let measuring =
        |error: &LoadError| Blame::Other(format!("its measurement failed, not its load: {error}"));
    let baseline = match trial.load(&candidates[0]) {
        Ok(loaded) => loaded,
        // Another model of this server makes room.
        Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why)),
        Err(error) => {
            let blame = trial.blame();
            // Smaller, it may fit: the largest that does, without a comparison.
            for (at, candidate) in candidates.iter().enumerate().skip(1).rev() {
                if let Ok(loaded) = trial.load(candidate) {
                    let why = format!("{} does not load: {error}", candidates[0].title());
                    return Ok(Decided::Outcome(undecided(loaded, at, Vec::new(), why, blame)));
                }
            }
            return Ok(Decided::NoForm(error, blame));
        }
    };
    let mut measured = Vec::new();
    match trial.measure(&baseline) {
        Ok(Some(found)) => measured.push((0, found)),
        Ok(None) => return Ok(Decided::Outcome(stopped(baseline, 0, measured))),
        Err(error) => {
            let blame = measuring(&error);
            let outcome = undecided(baseline, 0, measured, error.to_string(), blame);
            return Ok(Decided::Outcome(outcome));
        }
    }
    let base = measured[0].1;
    if base.tested[0] == 0 {
        // The drafter as the model is loaded with it on these devices: the same at every load.
        let why = "nothing was drafted with it as the model is loaded".to_owned();
        return Ok(Decided::Outcome(undecided(baseline, 0, measured, why, Blame::Drafter)));
    }
    if !base.counts() || candidates.len() == 1 {
        let outcome =
            Outcome { loaded: baseline, loaded_with: 0, measured, undecided: None, stopped: false };
        return Ok(Decided::Outcome(outcome));
    }
    let mut loaded = baseline;
    for (at, candidate) in candidates.iter().enumerate().skip(1) {
        trial.unload(loaded);
        loaded = match trial.load(candidate) {
            Ok(loaded) => loaded,
            Err(error) => {
                let blame = trial.blame();
                let why = format!("{} does not load: {error}", candidate.title());
                let loaded = trial.load(&candidates[0])?;
                return Ok(Decided::Outcome(undecided(loaded, 0, measured, why, blame)));
            }
        };
        match trial.measure(&loaded) {
            Ok(Some(found)) => {
                measured.push((at, found));
                if found.is_as_good_as(&base) {
                    let outcome = Outcome {
                        loaded,
                        loaded_with: at,
                        measured,
                        undecided: None,
                        stopped: false,
                    };
                    return Ok(Decided::Outcome(outcome));
                }
            }
            Ok(None) => return Ok(Decided::Outcome(stopped(loaded, at, measured))),
            Err(error) => {
                let blame = measuring(&error);
                let outcome = undecided(loaded, at, measured, error.to_string(), blame);
                return Ok(Decided::Outcome(outcome));
            }
        }
    }
    trial.unload(loaded);
    let loaded = trial.load(&candidates[0])?;
    let outcome = Outcome { loaded, loaded_with: 0, measured, undecided: None, stopped: false };
    Ok(Decided::Outcome(outcome))
}

/// The trial of a real load.
struct Real<'a> {
    options: &'a LoadOptions,
    kind: Kind,
    stop: &'a AtomicBool,
    one: &'a mut dyn FnMut(&LoadOptions) -> Result<Loaded, LoadError>,
    /// The texts the baseline was measured on, which the others are measured on too.
    texts: Option<usize>,
    /// What the devices hold ([`super::vram::rooms`]).
    rooms: &'a dyn Fn(&LoadOptions) -> Option<Rooms>,
    /// What they held when the last load began and when it had failed.
    last: Option<(Option<Rooms>, Option<Rooms>)>,
}

impl Trial for Real<'_> {
    type Loaded = Loaded;

    fn load(&mut self, candidate: &Candidate) -> Result<Loaded, LoadError> {
        let options = with(self.options, vec![candidate.drafter.clone()]);
        let before = (self.rooms)(&options);
        let loaded = (self.one)(&options);
        // Read when the failed load has given its memory back, as the plan read it before.
        self.last = loaded.is_err().then(|| (before, (self.rooms)(&options)));
        loaded
    }

    fn blame(&mut self) -> Blame {
        let (before, after) = self.last.take().unwrap_or_default();
        blame_of(before.as_ref(), after.as_ref())
    }

    fn measure(&mut self, loaded: &Loaded) -> Result<Option<Measured>, LoadError> {
        if self.stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        let begun = Instant::now();
        crate::progress::phase("measuring");
        let found = acceptance::measure(loaded, self.kind, self.options, self.texts, self.stop)?;
        if let Some(found) = found {
            let seconds = begun.elapsed().as_secs_f64();
            tracing::info!("drafter {}: {found}, in {seconds:.1} s", self.kind.name());
        }
        self.texts = self.texts.or(found.map(|found| found.texts));
        Ok(found)
    }

    fn unload(&mut self, loaded: Loaded) {
        loaded.unload();
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
}

mod away;
#[cfg(test)]
mod tests;
