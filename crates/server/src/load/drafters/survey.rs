//! What a first load measures of its drafters, as one plan with one limit (#492): in which form each
//! of them is kept, and which of them draft.
//!
//! **What may draft** is a [`Lineup`]: the MTP block, the DFlash drafter (beside the model's output
//! head, or on a device the model does not use), both, or none. A load without `--drafters` compares
//! those its model has; one that names them compares only where its DFlash drafter runs.
//!
//! **First the forms** ([`Survey::choose_forms`]): the drafters that nothing was chosen of yet are
//! loaded together, so that one load tells of both, as they are, then in two bits, then in four, and
//! the drafts that are right are counted. The smallest form that surely drafts as well is kept.
//!
//! **Then the lineups** ([`Survey::weigh`]): the model is loaded with each and answers the same
//! questions, in the same time, by the policy of a server. A lineup that costs more VRAM is taken
//! where it surely pays against the cheaper one ([`Survey::beats`]), so a gain within the noise goes
//! to the one with less. While two are not told apart and time is left, they are measured again;
//! what stays open then is said in the verdict, and measured again at a later start of the server.
//!
//! **The time**: all of it has [`LIMIT`] after the first load, which is a load's own. The load of
//! what was chosen is set aside first, and nothing is begun that would not end in time.
//!
//! **What does not load** is out of the comparison, and where nobody named the drafters so is what
//! has no room beside the other models of the server: none of them is unloaded to try it. Where what
//! was chosen does not load, its fallbacks are loaded in its place ([`Survey::fit_any`]).
//!
//! What loads and measures is a [`Bench`], so that a test decides over made-up speeds.

use std::time::{Duration, Instant};

use ares_model::drafters::Kind;

use super::away::Device;
use super::{Blame, Choice};
use crate::load::acceptance::{Against, Asked, COUNT_LIMIT, Measured, Speed, Time, Within};
use crate::load::{LoadError, join};
use crate::plan::Backend;
use crate::recommend::USEFUL_CONTEXT;

/// The most all of it takes beside the first load: the loads, the measurements and the load of what
/// was chosen.
pub(crate) const LIMIT: Duration = Duration::from_secs(480);

/// The part of [`LIMIT`] the forms may take where lineups are compared after them.
const FORMS_PART: u32 = 2;

/// The loads and counts there is time for where the first form is counted: three forms at the most.
const COUNTS: u32 = 3;

/// The least time in which a count may say something.
const COUNT_LEAST: Duration = Duration::from_secs(5);

/// The time of the first measurement of a lineup, at the least and at the most; a slow model may
/// have up to [`FIRST_LONGEST`] for the least that is asked.
const FIRST_LEAST: Duration = Duration::from_secs(15);
const FIRST_MOST: Duration = Duration::from_secs(60);
const FIRST_LONGEST: Duration = Duration::from_secs(120);

/// How much longer than the first the measurement of another lineup may take. One that is slower
/// than that counts by the answers it gave by then: without drafts a model answers at a third of the
/// speed, which half of the texts say as well.
const LONGER: f64 = 1.6;

/// A lineup that is this much faster at the least is not measured again: the machine does not drift
/// so far between two loads.
const CLEARLY: f64 = 0.10;

/// A gain below this is none: two lineups that are closer are as fast, and the cheaper one is kept.
const WORTH: f64 = 0.03;

/// What another load takes where nothing is known of it yet, for what a first start says of its
/// time.
const LOAD_LONG: Duration = Duration::from_secs(30);

/// The decision of what drafts, beside those of the forms, which have the drafters' names.
pub(super) const WHAT: &str = "what drafts";

/// The measurements of one lineup at the most.
const ROUNDS: usize = 3;

/// Where a DFlash drafter runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// Where the options say, or beside the model's output head.
    Head,
    /// On a device the model does not use.
    Own(Device),
}

/// What drafts in a load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lineup {
    pub mtp: bool,
    pub dflash: Option<Place>,
}

impl Lineup {
    pub const NONE: Self = Self { mtp: false, dflash: None };

    /// The drafters of `kinds`, a DFlash drafter at `place`.
    pub fn of(kinds: &[Kind], place: Place) -> Self {
        let dflash = kinds.contains(&Kind::Dflash).then_some(place);
        Self { mtp: kinds.contains(&Kind::Mtp), dflash }
    }

    pub fn has(self, kind: Kind) -> bool {
        match kind {
            Kind::Mtp => self.mtp,
            Kind::Dflash => self.dflash.is_some(),
        }
    }

    /// Its drafters.
    pub fn kinds(self) -> Vec<Kind> {
        [Kind::Mtp, Kind::Dflash].into_iter().filter(|kind| self.has(*kind)).collect()
    }

    /// The same drafters beside the model's output head.
    pub fn beside(self) -> Self {
        Self { dflash: self.dflash.map(|_| Place::Head), ..self }
    }

    /// The device of its own the DFlash drafter runs on.
    pub fn own(self) -> Option<Device> {
        match self.dflash {
            Some(Place::Own(device)) => Some(device),
            _ => None,
        }
    }

    /// What it takes of the machine, for the order in which lineups give way to each other: more
    /// drafters are more weights, and a device of its own is one more device.
    fn cost(self) -> u8 {
        match (self.mtp, self.dflash) {
            (false, None) => 0,
            (true, None) => 1,
            (false, Some(Place::Head)) => 2,
            (false, Some(Place::Own(_))) => 3,
            (true, Some(_)) => 4,
        }
    }

    /// How the model answers with it, for people.
    pub fn words(self) -> String {
        let with = match (self.mtp, self.dflash) {
            (false, None) => return "without a drafter".to_owned(),
            (true, None) => "with the MTP drafter",
            (false, Some(_)) => "with the DFlash drafter",
            (true, Some(_)) => "with the MTP and the DFlash drafter",
        };
        match self.own() {
            Some((backend, ordinal)) => format!("{with} on {}", backend.device_name(ordinal)),
            None => with.to_owned(),
        }
    }

    /// The lineup a [`std::fmt::Display`] of one says.
    pub fn read(text: &str) -> Option<Self> {
        let (names, place) = match text.split_once(" on ") {
            None => (text, Place::Head),
            Some((names, device)) => {
                let read = |backend: Backend| {
                    let ordinal = device.strip_prefix(backend.device_prefix())?.parse().ok()?;
                    Some(Place::Own((backend, ordinal)))
                };
                (names, [Backend::Cuda, Backend::Hip, Backend::Vulkan].into_iter().find_map(read)?)
            }
        };
        let kinds: &[Kind] = match names {
            "none" => &[],
            "mtp" => &[Kind::Mtp],
            "dflash" => &[Kind::Dflash],
            "mtp,dflash" => &[Kind::Mtp, Kind::Dflash],
            _ => return None,
        };
        Some(Self::of(kinds, place))
    }
}

/// As `--drafters` names it, with the device where the DFlash drafter has one of its own:
/// `mtp,dflash on CUDA1`.
impl std::fmt::Display for Lineup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<_> = self.kinds().iter().map(|kind| kind.name()).collect();
        f.write_str(if names.is_empty() { "none" } else { "" })?;
        f.write_str(&names.join(","))?;
        match self.own() {
            Some((backend, ordinal)) => write!(f, " on {}", backend.device_name(ordinal)),
            None => Ok(()),
        }
    }
}

/// The form of each drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Forms {
    pub mtp: Choice,
    pub dflash: Choice,
}

impl Forms {
    pub fn get(self, kind: Kind) -> Choice {
        match kind {
            Kind::Mtp => self.mtp,
            Kind::Dflash => self.dflash,
        }
    }

    pub fn set(&mut self, kind: Kind, form: Choice) {
        match kind {
            Kind::Mtp => self.mtp = form,
            Kind::Dflash => self.dflash = form,
        }
    }

    /// Whether the drafters of `lineup` have the same forms in `other`.
    fn same(self, other: Self, lineup: Lineup) -> bool {
        lineup.kinds().iter().all(|kind| self.get(*kind) == other.get(*kind))
    }
}

/// What a survey decides.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Asks {
    /// The lineups that are compared, in the order they are measured in; one: nothing is compared.
    pub lineups: Vec<Lineup>,
    /// The one that stands where nothing is measured.
    pub default: Lineup,
    /// The drafters whose form is chosen, each with its forms: first what the others are held
    /// against, then the smallest first.
    pub open: Vec<(Kind, Vec<Choice>)>,
    /// The forms chosen before, and the first of the open ones.
    pub forms: Forms,
    /// What is loaded, one after the other, where the lineup that is to draft does not load.
    pub fallbacks: Vec<Lineup>,
    /// Nobody named the drafters: one that has no room beside the other models gives way to a
    /// lineup with less, and no other model is unloaded for it.
    pub yields: bool,
    /// Other models of the server are loaded, which take room that a lineup may have alone.
    pub beside: bool,
}

impl Asks {
    /// Whether there is anything to measure.
    pub fn measures(&self) -> bool {
        self.lineups.len() > 1 || !self.open.is_empty()
    }

    /// The forms that are counted at the most, one after the other.
    fn forms(&self) -> u32 {
        self.open.iter().map(|(_, forms)| forms.len() as u32).max().unwrap_or(0)
    }

    /// The steps of the survey at the most, each a load and a measurement.
    pub fn steps(&self) -> u32 {
        let compared = if self.lineups.len() > 1 { self.lineups.len() * ROUNDS } else { 0 };
        self.forms() + compared as u32
    }

    /// What it is to decide: a form for each drafter that has none, and what drafts ([`WHAT`]).
    pub fn decisions(&self) -> Vec<&'static str> {
        let forms = self.open.iter().map(|(kind, _)| kind.name());
        forms.chain((self.lineups.len() > 1).then_some(WHAT)).collect()
    }

    /// The time it takes at the most beside the load itself.
    pub fn most(&self) -> Duration {
        match self.lineups.len() > 1 {
            true => LIMIT,
            // Of the forms alone: the counts, and the loads between them.
            false => LIMIT.min(self.forms() * (COUNT_LIMIT * self.open.len() as u32 + LOAD_LONG)),
        }
    }
}

/// How the choice of a drafter's form ended.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Chosen {
    /// The form it drafts in from here on.
    pub form: Choice,
    /// What each form got right.
    pub measured: Vec<(Choice, Measured)>,
    pub how: How,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum How {
    Decided,
    /// Nothing was decided, why, and whose that is.
    Undecided(String, Blame),
    /// The time was over.
    Late(String),
    /// A stop ended it, which says nothing of the drafter.
    Stopped,
}

/// Which lineup drafts, as measured.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Verdict {
    pub lineup: Lineup,
    /// The lineups it was not told apart from.
    pub open: Vec<Lineup>,
    /// Those of the open ones that did not load.
    pub unloaded: Vec<Lineup>,
    /// One of them had no room beside the other models, or none for a useful context.
    pub no_room: bool,
    /// The numbers, in words.
    pub said: String,
}

/// A lineup that was to draft and did not load.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GaveWay {
    pub lineup: Lineup,
    pub why: String,
    /// Whose that is; `None`: it had no room beside the other models.
    pub blame: Option<Blame>,
}

/// Why a lineup is out of the comparison.
#[derive(Clone, Debug)]
enum Out {
    /// No form of it loaded.
    Unloaded(String),
    /// It had no room beside the other models.
    NoRoom(String),
    /// Its measurement did not end; whether that holds for the next one too.
    Slow(String, bool),
}

impl Out {
    fn why(&self) -> &str {
        match self {
            Out::Unloaded(why) | Out::NoRoom(why) | Out::Slow(why, _) => why,
        }
    }

    fn for_good(&self) -> bool {
        matches!(self, Out::Slow(_, true))
    }

    fn loaded(&self) -> bool {
        matches!(self, Out::Slow(..))
    }
}

/// What loads and measures for a survey.
pub(super) trait Bench {
    fn now(&self) -> Instant;

    /// Loads the model with `lineup` in `forms`, once what is loaded is unloaded; returns the
    /// tokens of context it serves.
    fn load(&mut self, lineup: Lineup, forms: Forms) -> Result<u32, LoadError>;

    /// Whose the failure of the load just before is.
    fn blame(&mut self) -> Blame;

    /// `forms` with the next smaller form of the one drafter of `lineup` that saves the most by
    /// it, which is there then; `None` where no drafter of it has a smaller one.
    fn smaller(&mut self, lineup: Lineup, forms: Forms) -> Option<Forms>;

    /// What the drafter of `kind` gets right in the model that is loaded, counted for at most so
    /// long; `None` when a stop ended it.
    fn right(&mut self, kind: Kind, time: Duration) -> Result<Option<Measured>, LoadError>;

    /// How fast the model that is loaded is, with its drafters or as if it had none, measured in
    /// its time by what the first measurement asked.
    fn speed(
        &mut self,
        drafts: bool,
        asked: &mut Option<Asked>,
        time: Time,
    ) -> Result<Within, LoadError>;

    /// Whether the model that is loaded with drafters and `context` tokens says all there is to know
    /// of one without: a dense model, whose weights are all on the devices, with a context that is
    /// of use or was named. A mixture without drafters has more of its experts in VRAM, and a dense
    /// one may have a context of use that the drafters take: it is loaded to be measured.
    fn none_with_any(&self, context: u32) -> bool;

    /// Whether a load finds more of the model's files in RAM than the one before it: a mixture,
    /// whose experts come from the drive too. Of two lineups the later one is at an advantage then.
    fn warms_up(&self) -> bool;

    fn stopped(&self) -> bool;

    /// The form of the drafter of `kind` is chosen: to be kept, and said.
    fn chosen(&mut self, kind: Kind, chosen: &Chosen);

    /// Which lineup drafts is decided: to be kept, and said.
    fn decided(&mut self, verdict: &Verdict);
}

/// What a survey left loaded.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Found {
    pub lineup: Lineup,
    pub forms: Forms,
    /// Where a drafter was loaded in a smaller form than the one chosen: why, and whose the failure
    /// of the chosen one is.
    pub shrunk: Option<(String, Blame)>,
    /// The lineups that were to draft before it and did not load.
    pub gave_way: Vec<GaveWay>,
    /// Why which lineup drafts was not decided, where the measurement ended before it was.
    pub undecided: Option<String>,
}

/// Why a survey left nothing loaded.
#[derive(Debug)]
pub(super) enum Failed {
    /// No form of the drafters of this lineup loads, by the first of its loads.
    NoForm(Lineup, LoadError, Blame),
    /// A load failed for another reason: a lack of room beside another model where nothing may give
    /// way, a stop, the model itself.
    Load(LoadError),
}

impl From<LoadError> for Failed {
    fn from(error: LoadError) -> Self {
        Self::Load(error)
    }
}

/// A lineup that is compared.
#[derive(Clone, Debug)]
struct Run {
    lineup: Lineup,
    speeds: Vec<Speed>,
    /// The places of its measurements among all of them.
    at: Vec<usize>,
    /// How often it was measured, with what was measured too early to count.
    looks: usize,
    context: u32,
    out: Option<Out>,
}

/// The state of a survey.
struct Survey<'a, B> {
    bench: &'a mut B,
    asks: &'a Asks,
    forms: Forms,
    /// What is loaded, and the tokens of context it serves.
    loaded: Option<(Lineup, Forms, u32)>,
    /// The lineups that are loaded in smaller forms than the chosen ones, with why.
    shrunk: Vec<(Lineup, Forms, String, Blame)>,
    /// When the first load had ended; nothing is measured before.
    begun: Option<Instant>,
    /// What the last load took.
    load: Duration,
    runs: Vec<Run>,
    gave_way: Vec<GaveWay>,
    stopped: bool,
    /// Why the comparison ended without a verdict.
    undecided: Option<String>,
}

/// Measures what `asks` says by `bench` and leaves the model loaded with what was chosen.
pub(super) fn survey<B: Bench>(asks: &Asks, bench: &mut B) -> Result<Found, Failed> {
    let runs = asks.lineups.iter().map(|lineup| Run {
        lineup: *lineup,
        speeds: Vec::new(),
        at: Vec::new(),
        looks: 0,
        context: 0,
        out: None,
    });
    let mut survey = Survey {
        bench,
        asks,
        forms: asks.forms,
        loaded: None,
        shrunk: Vec::new(),
        begun: None,
        load: Duration::ZERO,
        runs: runs.collect(),
        gave_way: Vec::new(),
        stopped: false,
        undecided: None,
    };
    survey.choose_forms()?;
    let verdict = match asks.lineups.len() > 1 && !survey.stopped {
        true => survey.weigh()?,
        false => None,
    };
    let lineup = verdict.as_ref().map_or(asks.default, |verdict| verdict.lineup);
    // What was measured is kept whatever the last load does. Where nothing was, since nothing else
    // loads, that says something of the drafters only once the model loads without them.
    let measured = survey.runs.iter().any(|run| !run.speeds.is_empty());
    if let Some(verdict) = verdict.as_ref().filter(|_| measured) {
        survey.bench.decided(verdict);
    }
    // A stop leaves the model as it is loaded: nothing is loaded any more.
    if !(survey.stopped && survey.loaded.is_some()) {
        if asks.measures() && survey.loaded.is_none_or(|(of, ..)| of != lineup) {
            crate::progress::last_step();
        }
        survey.fit_any(lineup)?;
    }
    if let Some(verdict) = verdict.as_ref().filter(|_| !measured) {
        survey.bench.decided(verdict);
    }
    let (lineup, forms, _) = survey.loaded.expect("a load ended or the function returned");
    // A form that was held while the forms were chosen is said and kept already.
    let shrunk = survey.shrunk.iter().find(|(of, ..)| *of == lineup);
    let shrunk = shrunk
        .filter(|_| !forms.same(survey.forms, lineup))
        .map(|(_, _, why, blame)| (why.clone(), blame.clone()));
    let stopped = survey.stopped.then(|| "a stop ended the load".to_owned());
    let Survey { gave_way, undecided, .. } = survey;
    Ok(Found { lineup, forms, shrunk, gave_way, undecided: undecided.or(stopped) })
}

impl<B: Bench> Survey<'_, B> {
    /// What is left of `limit` since the first load.
    fn left(&self, limit: Duration) -> Duration {
        let begun = self.begun.unwrap_or_else(|| self.bench.now());
        limit.saturating_sub(self.bench.now().saturating_duration_since(begun))
    }

    /// The forms `lineup` is loaded in: the chosen ones, or the smaller ones that fit.
    fn forms_of(&self, lineup: Lineup) -> Forms {
        self.shrunk
            .iter()
            .find(|(of, ..)| *of == lineup)
            .map_or(self.forms, |(_, forms, ..)| *forms)
    }

    fn load(&mut self, lineup: Lineup, forms: Forms) -> Result<(), LoadError> {
        self.loaded = None;
        let begun = self.bench.now();
        let context = self.bench.load(lineup, forms)?;
        self.load = self.bench.now().saturating_duration_since(begun);
        self.begun.get_or_insert_with(|| self.bench.now());
        self.loaded = Some((lineup, forms, context));
        Ok(())
    }

    /// Loads `lineup` in its forms, or where they do not load in the next smaller ones that do.
    fn fit(&mut self, lineup: Lineup) -> Result<(), Failed> {
        let mut forms = self.forms_of(lineup);
        let same = |(of, with, _): &(Lineup, Forms, u32)| *of == lineup && with.same(forms, lineup);
        if self.loaded.as_ref().is_some_and(same) {
            return Ok(());
        }
        let mut first: Option<(LoadError, Blame)> = None;
        loop {
            match self.load(lineup, forms) {
                Ok(()) => break,
                Err(LoadError::NoRoom(why)) => return Err(LoadError::NoRoom(why).into()),
                Err(error) if lineup == Lineup::NONE || self.bench.stopped() => {
                    return Err(error.into());
                }
                Err(error) => {
                    let blame = self.bench.blame();
                    let (error, blame) = first.take().unwrap_or((error, blame));
                    let Some(next) = self.bench.smaller(lineup, forms) else {
                        return Err(Failed::NoForm(lineup, error, blame));
                    };
                    tracing::warn!(
                        "drafters {lineup}: the load failed, and a smaller form is tried: {error}"
                    );
                    first = Some((error, blame));
                    forms = next;
                }
            }
        }
        if let Some((error, blame)) = first {
            self.shrunk.retain(|(of, ..)| *of != lineup);
            self.shrunk.push((lineup, forms, error.to_string(), blame));
        }
        Ok(())
    }

    /// Loads `lineup`, or what stands in for it where it does not load: the DFlash drafter beside
    /// the head in place of the one on a device of its own (the device may have lost room to
    /// another program since it was measured, which says nothing of the drafter beside the head),
    /// and then the fallbacks of what was asked.
    fn fit_any(&mut self, lineup: Lineup) -> Result<(), Failed> {
        let mut chain = vec![lineup];
        for next in std::iter::once(lineup.beside()).chain(self.asks.fallbacks.iter().copied()) {
            let run = self.runs.iter().find(|run| run.lineup == next);
            let failed = next != Lineup::NONE && run.is_some_and(|run| run.out.is_some());
            if !chain.contains(&next) && !failed {
                chain.push(next);
            }
        }
        chain.retain(|next| !self.gave_way.iter().any(|gave| gave.lineup == *next));
        for (at, next) in chain.iter().enumerate() {
            let Some(after) = chain.get(at + 1) else { return self.fit(*next) };
            let (why, blame) = match self.fit(*next) {
                Err(Failed::NoForm(_, error, blame)) => (error.to_string(), Some(blame)),
                Err(Failed::Load(LoadError::NoRoom(why))) if self.asks.yields => (why, None),
                fitted => return fitted,
            };
            tracing::warn!(
                "drafters: the load with {next} failed, so the model is loaded with {after}: {why}"
            );
            if next.own().is_none() {
                self.gave_way.push(GaveWay { lineup: *next, why, blame });
            }
        }
        Ok(())
    }

    /// Takes `lineup` out of the comparison, since it had no room beside the other models: nobody
    /// named it, so none of them is unloaded for it.
    fn no_room(&mut self, lineup: Lineup, why: &str) {
        tracing::info!("drafters {lineup}: no room beside the other models: {why}");
        if let Some(run) = self.runs.iter_mut().find(|run| run.lineup == lineup) {
            run.out = Some(Out::NoRoom(format!("it had no room beside the other models: {why}")));
        }
    }

    /// Takes `lineup` out of the comparison, since no form of it loads. It is tried again at a later
    /// start: what held it may have been the machine's, and a plan that refuses it takes no time.
    fn unloadable(&mut self, lineup: Lineup, error: &LoadError, blame: &Blame) {
        let why = match blame {
            Blame::Drafter => format!("it does not load: {error}"),
            Blame::Other(not) => {
                format!("it did not load, which says nothing of it ({not}): {error}")
            }
        };
        if let Some(run) = self.runs.iter_mut().find(|run| run.lineup == lineup) {
            run.out = Some(Out::Unloaded(why));
        }
    }

    /// Chooses the form of every drafter nothing was chosen of, all in the same loads; where they
    /// do not load together, each in loads of its own.
    fn choose_forms(&mut self) -> Result<(), Failed> {
        let kinds: Vec<Kind> = self.asks.open.iter().map(|(kind, _)| *kind).collect();
        if kinds.is_empty() {
            return Ok(());
        }
        let has = |lineup: &&Lineup| kinds.iter().all(|kind| lineup.has(*kind));
        let all = *self.asks.lineups.iter().find(has).unwrap_or(&self.asks.default);
        if self.choose_together(all, &kinds)? || kinds.len() < 2 {
            return Ok(());
        }
        for kind in kinds {
            let alone = |lineup: &&Lineup| lineup.kinds() == [kind];
            if let Some(alone) = self.asks.lineups.iter().find(alone) {
                self.choose_together(*alone, &[kind])?;
            }
        }
        Ok(())
    }

    /// Chooses the forms of the drafters `kinds` of `lineup`; whether it loads at all.
    fn choose_together(&mut self, lineup: Lineup, kinds: &[Kind]) -> Result<bool, Failed> {
        let words = lineup.words();
        crate::progress::step(&format!("writes {words} and counts the guesses that are right"));
        match self.fit(lineup) {
            Ok(()) => {}
            Err(Failed::NoForm(_, error, blame)) if self.asks.lineups.len() > 1 => {
                self.unloadable(lineup, &error, &blame);
                return Ok(false);
            }
            Err(Failed::Load(LoadError::NoRoom(why)))
                if self.asks.yields && self.asks.lineups.len() > 1 =>
            {
                self.no_room(lineup, &why);
                return Ok(false);
            }
            // Nothing is compared: what stands in for it is loaded at the end.
            Err(Failed::NoForm(_, error, blame)) if !self.asks.fallbacks.is_empty() => {
                let (why, blame) = (error.to_string(), Some(blame));
                self.gave_way.push(GaveWay { lineup, why, blame });
                return Ok(false);
            }
            Err(Failed::Load(LoadError::NoRoom(why)))
                if self.asks.yields && !self.asks.fallbacks.is_empty() =>
            {
                self.gave_way.push(GaveWay { lineup, why, blame: None });
                return Ok(false);
            }
            Err(failed) => return Err(failed),
        }
        let limit = if self.asks.lineups.len() > 1 { LIMIT / FORMS_PART } else { LIMIT };
        let (_, loaded, _) = self.loaded.expect("just loaded");
        let mut open: Vec<Open> = Vec::new();
        for kind in kinds {
            let of = self.asks.open.iter().find(|(of, _)| of == kind);
            let candidates = of.expect("an open drafter").1.clone();
            let form = loaded.get(*kind);
            if form != candidates[0] {
                // The first does not fit: what loaded is taken, without a comparison.
                let shrunk = self.shrunk.iter().find(|(of, ..)| *of == lineup);
                let (_, _, error, blame) = shrunk.expect("a smaller form was loaded");
                let why = format!("{} does not load: {error}", candidates[0].title());
                let how = How::Undecided(why, blame.clone());
                self.end(*kind, Chosen { form, measured: Vec::new(), how });
                continue;
            }
            open.push(Open { kind: *kind, candidates, at: 0, measured: Vec::new() });
        }
        // A model so slow that another form could not be counted after it is not counted for long.
        let mut each = (limit / COUNTS).saturating_sub(self.load) / open.len().max(1) as u32;
        // Where the load took all of it, a count would say nothing, and nothing of the drafter.
        if each < COUNT_LEAST {
            let why = format!(
                "a load takes {:.0} s, which leaves {:.0} s to count its drafts",
                self.load.as_secs_f64(),
                each.as_secs_f64()
            );
            for Open { kind, candidates, measured, .. } in open {
                let how = How::Late(why.clone());
                self.end(kind, Chosen { form: candidates[0], measured, how });
            }
            return Ok(true);
        }
        while !open.is_empty() {
            let begun = self.bench.now();
            let mut left = Vec::new();
            for drafter in open {
                left.extend(self.count(drafter, each)?);
                if self.stopped {
                    return Ok(true);
                }
            }
            open = left;
            if open.is_empty() {
                break;
            }
            each = COUNT_LIMIT;
            // One more load and count, and the load of what is chosen.
            let counted = self.bench.now().saturating_duration_since(begun);
            let needs = 2 * self.load + counted;
            if self.left(limit) < needs {
                let why = format!(
                    "another load and count take {:.0} s, and {:.0} s of the time are left",
                    needs.as_secs_f64(),
                    self.left(limit).as_secs_f64()
                );
                for drafter in open {
                    let Open { kind, candidates, measured, .. } = drafter;
                    let how = How::Late(why.clone());
                    self.end(kind, Chosen { form: candidates[0], measured, how });
                }
                break;
            }
            // The others stay as they were loaded, smaller where they did not fit as chosen.
            let mut forms = self.forms_of(lineup);
            for drafter in &open {
                forms.set(drafter.kind, drafter.candidates[drafter.at]);
            }
            let smaller = join(open.iter().map(|o| o.candidates[o.at].title()), " and ");
            crate::progress::step(&format!("the same with a smaller copy of it ({smaller})"));
            match self.load(lineup, forms) {
                Ok(()) => {}
                Err(LoadError::NoRoom(why)) if !self.asks.yields => {
                    return Err(LoadError::NoRoom(why).into());
                }
                Err(error) if self.bench.stopped() => return Err(error.into()),
                Err(error) => {
                    // Not expected of a smaller one.
                    let blame = match &error {
                        LoadError::NoRoom(_) => Blame::Other("beside the other models".to_owned()),
                        _ => self.bench.blame(),
                    };
                    for drafter in open {
                        let Open { kind, candidates, at, measured } = drafter;
                        let why = format!("{} does not load: {error}", candidates[at].title());
                        let how = How::Undecided(why, blame.clone());
                        self.end(kind, Chosen { form: candidates[0], measured, how });
                    }
                    break;
                }
            }
        }
        Ok(true)
    }

    /// The choice of a drafter's form ended.
    fn end(&mut self, kind: Kind, chosen: Chosen) {
        self.forms.set(kind, chosen.form);
        // A drafter that fits smaller alone is loaded so in every lineup from here on.
        for (_, forms, ..) in &mut self.shrunk {
            forms.set(kind, chosen.form);
        }
        self.bench.chosen(kind, &chosen);
    }

    /// Counts what the form of `drafter` that is loaded gets right, in at most `time`; the drafter
    /// again where another form is to be tried.
    fn count(&mut self, mut drafter: Open, time: Duration) -> Result<Option<Open>, Failed> {
        let form = drafter.candidates[drafter.at];
        let found = match self.bench.right(drafter.kind, time.min(COUNT_LIMIT)) {
            Ok(Some(found)) => found,
            Ok(None) => {
                self.stopped = true;
                let how = How::Stopped;
                self.end(drafter.kind, Chosen { form, measured: drafter.measured, how });
                return Ok(None);
            }
            // It says nothing of the drafter: the chat template, an engine that ended.
            Err(error) => {
                let blame = Blame::Other(format!("its measurement failed, not its load: {error}"));
                let how = How::Undecided(error.to_string(), blame);
                self.end(drafter.kind, Chosen { form, measured: drafter.measured, how });
                return Ok(None);
            }
        };
        drafter.measured.push((form, found));
        let base = drafter.measured[0].1;
        let ended = if drafter.at > 0 {
            found.is_as_good_as(&base).then_some((form, How::Decided))
        } else if base.tested[0] == 0 && time < COUNT_LIMIT {
            let why = format!("nothing was drafted in the {:.0} s there were", time.as_secs_f64());
            Some((form, How::Late(why)))
        } else if base.tested[0] == 0 {
            // The drafter as the model is loaded with it on these devices: the same at every load.
            let why = "nothing was drafted with it as the model is loaded".to_owned();
            Some((form, How::Undecided(why, Blame::Drafter)))
        } else if !base.counts() && time < COUNT_LIMIT {
            let why = format!("{base}, in the {:.0} s there were", time.as_secs_f64());
            Some((form, How::Late(why)))
        } else {
            (!base.counts()).then_some((form, How::Decided))
        };
        drafter.at += 1;
        let ended = ended.or((drafter.at == drafter.candidates.len())
            .then_some((drafter.candidates[0], How::Decided)));
        match ended {
            Some((form, how)) => {
                self.end(drafter.kind, Chosen { form, measured: drafter.measured, how });
                Ok(None)
            }
            None => Ok(Some(drafter)),
        }
    }

    /// Whether the model that is loaded can be measured as `lineup`.
    fn stands_for(&self, lineup: Lineup) -> bool {
        let forms = self.forms_of(lineup);
        match &self.loaded {
            Some((of, with, _)) if *of == lineup => with.same(forms, lineup),
            Some((_, _, context)) => lineup == Lineup::NONE && self.bench.none_with_any(*context),
            None => false,
        }
    }

    /// Compares the lineups by their speed; `None` where that ended without a verdict.
    fn weigh(&mut self) -> Result<Option<Verdict>, Failed> {
        let mut asked: Option<Asked> = None;
        let mut gave_up = None;
        while let Some(at) = self.next() {
            let lineup = self.runs[at].lineup;
            let there = self.stands_for(lineup);
            let time = match &asked {
                None => self.first_share(there),
                Some(first) => self.later_share(there, first.took),
            };
            let Some(time) = time else { break };
            let more = if self.runs[at].looks > 0 { " once more" } else { "" };
            crate::progress::step(&format!("times answers {}{more}", lineup.words()));
            if !there {
                match self.fit(lineup) {
                    Ok(()) => {}
                    Err(Failed::NoForm(_, error, blame)) => {
                        self.unloadable(lineup, &error, &blame);
                        continue;
                    }
                    Err(Failed::Load(LoadError::NoRoom(why))) if self.asks.yields => {
                        self.no_room(lineup, &why);
                        continue;
                    }
                    // The model alone does not load where it did with drafters: something of the
                    // moment, which leaves the others to compare.
                    Err(Failed::Load(error))
                        if lineup == Lineup::NONE
                            && self.runs.iter().any(|run| !run.speeds.is_empty())
                            && !self.bench.stopped()
                            && !matches!(error, LoadError::NoRoom(_)) =>
                    {
                        let blame = Blame::Other("the model loaded with its drafters".to_owned());
                        self.unloadable(lineup, &error, &blame);
                        continue;
                    }
                    Err(failed) => return Err(failed),
                }
            }
            let begun = self.bench.now();
            let context = self.loaded.map_or(0, |(_, _, context)| context);
            let found = self.bench.speed(lineup != Lineup::NONE, &mut asked, time);
            let took = self.bench.now().saturating_duration_since(begun).as_secs_f64();
            match found {
                Ok(Within::Speed(speed)) => {
                    tracing::info!(
                        "drafters {lineup}: {speed}, with a context of {context} tokens, measured \
                         in {took:.0} s"
                    );
                    crate::progress::came_out(&speed.words());
                    // Measured before what it lost to, it was measured on a colder machine.
                    let early = self.best().is_some_and(|best| self.earlier(at, best));
                    let place = 1 + self.runs.iter().flat_map(|r| &r.at).max().map_or(0, |at| *at);
                    let run = &mut self.runs[at];
                    if early {
                        run.speeds.clear();
                        run.at.clear();
                    }
                    run.context = context;
                    run.speeds.push(speed);
                    run.at.push(place);
                    run.looks += 1;
                }
                Ok(Within::TooSlow(why)) => match &asked {
                    None => {
                        gave_up = Some(format!("given up with {lineup}: {why}"));
                        break;
                    }
                    // Far slower than the first, or it had less time than that would need.
                    Some(first) => {
                        let sure = time.most >= first.took.mul_f64(1.5);
                        let took = first.took.as_secs_f64();
                        let why = format!("{why}, where the first took {took:.0} s");
                        self.runs[at].out = Some(Out::Slow(why, sure));
                    }
                },
                Ok(Within::Stopped) => {
                    self.stopped = true;
                    return Ok(None);
                }
                Err(error) => {
                    tracing::warn!(
                        "drafters: which of them draft is not decided, since the measurement \
                         failed, and the next load measures again: {error}"
                    );
                    self.undecided =
                        Some(format!("the measurement of what drafts failed: {error}"));
                    // The engine may have ended with it.
                    self.loaded = None;
                    return Ok(None);
                }
            }
        }
        Ok(Some(self.verdict(gave_up)))
    }

    /// The time of the first measurement, where the model is loaded for it already (`there`) or
    /// not: its part of what the loads leave of the time, those of the lineups still to come, one
    /// for a second look and the last one. `None` where it cannot end in time.
    fn first_share(&self, there: bool) -> Option<Time> {
        let come: Vec<_> = self.runs.iter().filter(|r| r.out.is_none()).collect();
        let context = self.loaded.map_or(u32::MAX, |(_, _, context)| context);
        let with_any =
            |run: &&&Run| run.lineup == Lineup::NONE && self.bench.none_with_any(context);
        let free = come.iter().filter(with_any).count() + usize::from(there);
        let loads = come.len().saturating_sub(free) as u32 + 2;
        let left = self.left(LIMIT);
        let own = if there { Duration::ZERO } else { self.load };
        if left < own + FIRST_LEAST + self.load {
            return None;
        }
        // Another may take half as long again.
        let parts = 1.5 * (come.len() as f64 + 1.0);
        let part = left.saturating_sub(loads * self.load).div_f64(parts);
        let share = part.clamp(FIRST_LEAST, FIRST_MOST);
        // The least that is asked leaves another lineup its load and as much time.
        let most = left.saturating_sub(own + 2 * self.load) / 2;
        Some(Time { share, most: most.min(FIRST_LONGEST).max(share) })
    }

    /// The time of another measurement, whose model is loaded already (`there`) or not and where
    /// the first took `took`; `None` where it would not end in time.
    fn later_share(&self, there: bool, took: Duration) -> Option<Time> {
        let own = if there { Duration::ZERO } else { self.load };
        let room = self.left(LIMIT).checked_sub(own + self.load)?;
        let time = room.min(took.mul_f64(LONGER).max(FIRST_LEAST));
        (room >= took && !room.is_zero()).then_some(Time { share: time, most: time })
    }

    /// The lineup to measure next: every one once, then what is not told apart from the best.
    fn next(&self) -> Option<usize> {
        // One that is left alone is compared with nothing.
        if self.runs.iter().filter(|run| run.out.is_none()).count() < 2 {
            return None;
        }
        let waits = |at: &usize| {
            let run = &self.runs[*at];
            run.speeds.is_empty() && run.out.is_none()
        };
        // A drafter beside the head is looked at last where it is measured on a device of its own
        // too, which leaves the model's device more room.
        let all = || 0..self.runs.len();
        let first = all().find(|at| waits(at) && self.own_twin(*at).is_none());
        if let Some(at) = first.or_else(|| all().find(waits)) {
            return Some(at);
        }
        let best = self.best()?;
        // The one that comes closest, and of the two the one measured less often, or that is not
        // loaded: another load of it says how far two loads of one lineup are apart.
        let gain = |at: usize| {
            let found = together(&self.runs[at]).against(&together(&self.runs[best]));
            found.map_or(f64::MIN, |found| found.gain)
        };
        let mut rivals = self.not_told_apart(best);
        rivals.retain(|at| !self.runs[*at].speeds.is_empty());
        rivals.sort_by(|a, b| gain(*b).total_cmp(&gain(*a)));
        let again = |at: &usize| self.runs[*at].looks < ROUNDS;
        if let Some(early) = rivals.iter().find(|at| self.earlier(**at, best) && again(at)) {
            return Some(*early);
        }
        let mut pair = [*rivals.first()?, best];
        pair.sort_by_key(|at| {
            let run = &self.runs[*at];
            (run.looks, self.stands_for(run.lineup))
        });
        pair.into_iter().find(again)
    }

    /// Whether the lineup at `at` was measured only before the one at `best`, on a machine that
    /// warms up from load to load ([`Bench::warms_up`]).
    fn earlier(&self, at: usize, best: usize) -> bool {
        let (last, first) = (self.runs[at].at.iter().max(), self.runs[best].at.iter().min());
        at != best && self.bench.warms_up() && last.zip(first).is_some_and(|(a, b)| a < b)
    }

    /// The lineup that has the DFlash drafter of the one at `at` on a device of its own, where
    /// that is compared.
    fn own_twin(&self, at: usize) -> Option<usize> {
        let beside = self.runs[at].lineup;
        let twin = |run: &Run| {
            run.lineup.own().is_some() && run.lineup.beside() == beside && run.out.is_none()
        };
        self.runs.iter().position(twin).filter(|twin| *twin != at)
    }

    /// The best of the lineups measured: from the cheapest on, each that beats the best so far.
    fn best(&self) -> Option<usize> {
        let mut measured: Vec<usize> =
            (0..self.runs.len()).filter(|at| !self.runs[*at].speeds.is_empty()).collect();
        measured.retain(|at| self.runs[*at].out.is_none());
        measured.sort_by_key(|at| self.runs[*at].lineup.cost());
        measured.into_iter().reduce(|best, next| {
            if self.beats(&self.runs[next], &self.runs[best]) { next } else { best }
        })
    }

    /// Whether `dear`, which costs more, drafts instead of `cheap`: it surely pays by all of their
    /// measurements together, no pair of them says otherwise, and the VRAM it takes leaves a
    /// useful context, or as much as the other has.
    fn beats(&self, dear: &Run, cheap: &Run) -> bool {
        let every = |a: &Speed| {
            cheap.speeds.iter().all(|b| a.against(b).is_some_and(|found| found.gain > 0.0))
        };
        !short_of_context(dear, cheap)
            && compare(dear, cheap).is_some_and(|found| found.pays)
            && dear.speeds.iter().all(every)
    }

    /// The lineups that `best` is not surely better than, or not surely as good as: those not
    /// measured, and those a second look may turn.
    fn not_told_apart(&self, best: usize) -> Vec<usize> {
        let champion = &self.runs[best];
        let open = |at: &usize| {
            let run = &self.runs[*at];
            if *at == best {
                return false;
            }
            if let Some(out) = &run.out {
                return !out.for_good();
            }
            if run.speeds.is_empty() {
                // Slower on a device of its own than what drafts, the DFlash drafter is hardly
                // faster beside the head.
                return self.own_twin(*at).is_none_or(|twin| twin == best);
            }
            let looks = run.speeds.len() + champion.speeds.len();
            let twice = run.speeds.len().min(champion.speeds.len()) > 1;
            let (dear, cheap) = if run.lineup.cost() > champion.lineup.cost() {
                (run, champion)
            } else {
                (champion, run)
            };
            if short_of_context(dear, cheap) {
                return false;
            }
            if self.earlier(*at, best) {
                return true;
            }
            let Some(found) = compare(dear, cheap) else { return true };
            if std::ptr::eq(dear, champion) && self.beats(dear, cheap) {
                // Taken: by far, or by more than one look.
                return found.least < CLEARLY && looks < 3;
            }
            // Not taken: surely no gain worth it, or none that a second look showed, or a sure one
            // that every look says costs too much.
            let costs = |found: Against| found.least > 0.0 && !found.pays;
            let never = |a: &Speed| cheap.speeds.iter().all(|b| a.against(b).is_some_and(costs));
            found.most >= WORTH
                && (looks < 3 || found.gain >= WORTH)
                && !(twice && dear.speeds.iter().all(never))
        };
        (0..self.runs.len()).filter(open).collect()
    }

    /// Of the lineups `open` against the model without drafters (`none`) the one that is likely
    /// faster, for no more than a drafter may cost: the default, or the one that gains the most.
    fn likely(&self, none: usize, open: &[usize]) -> Option<usize> {
        let gain = |at: &usize| {
            let run = &self.runs[*at];
            if run.out.is_some() || short_of_context(run, &self.runs[none]) {
                return None;
            }
            let found = compare(run, &self.runs[none])?;
            (found.gain >= WORTH && found.affordable).then_some((*at, found.gain))
        };
        let likely: Vec<_> = open.iter().filter_map(gain).collect();
        let default = likely.iter().find(|(at, _)| self.runs[*at].lineup == self.asks.default);
        let most = || likely.iter().max_by(|a, b| a.1.total_cmp(&b.1));
        default.or_else(most).map(|(at, _)| *at)
    }

    /// The verdict over what was measured; `gave_up` says why nothing could be.
    fn verdict(&self, gave_up: Option<String>) -> Verdict {
        let took = LIMIT.saturating_sub(self.left(LIMIT)).as_secs_f64();
        let asks = self.asks;
        let default = self.runs.iter().position(|run| run.lineup == asks.default);
        let stands = |at: &usize| self.runs[*at].out.is_none();
        let measured = self.runs.iter().filter(|run| !run.speeds.is_empty()).count();
        // One alone was compared with nothing: the default stands, where it loads.
        let best = match default.filter(stands) {
            Some(default) if measured < 2 && gave_up.is_none() => Some(default),
            Some(default) if gave_up.is_some() => Some(default),
            _ => self.best(),
        };
        let lineup = best.map_or_else(
            || match self.runs.iter().find(|run| run.out.is_none()) {
                Some(run) => run.lineup,
                None => Lineup::NONE,
            },
            |at| self.runs[at].lineup,
        );
        // Too slow to be measured is so at the next start too.
        let mut open = match (best, &gave_up) {
            (_, Some(_)) => Vec::new(),
            (Some(best), None) => self.not_told_apart(best),
            (None, None) => (0..self.runs.len())
                .filter(|at| self.runs[*at].out.as_ref().is_some_and(|out| !out.for_good()))
                .collect(),
        };
        // In doubt between a drafter and none the drafter drafts until they are told apart, the
        // default before others.
        let (mut best, mut lineup) = (best, lineup);
        if let Some(none) = best.filter(|_| lineup == Lineup::NONE)
            && let Some(drafts) = self.likely(none, &open)
        {
            open.retain(|at| *at != drafts);
            open.push(none);
            (best, lineup) = (Some(drafts), self.runs[drafts].lineup);
        }
        // What leaves too short a context beside another model may not alone.
        let short = |at: &usize| {
            let run = &self.runs[*at];
            let than = best.map(|best| &self.runs[best]);
            !open.contains(at)
                && run.out.is_none()
                && !run.speeds.is_empty()
                && than.is_some_and(|than| short_of_context(run, than))
        };
        let short: Vec<usize> =
            (0..self.runs.len()).filter(|at| asks.beside && short(at)).collect();
        open.extend(&short);
        let mut said: Vec<String> = Vec::new();
        said.extend(gave_up);
        for run in &self.runs {
            said.push(match (&run.out, run.speeds.is_empty()) {
                (Some(out), _) => format!("{}: {}", run.lineup, out.why()),
                (None, true) => format!("{} was not measured", run.lineup),
                (None, false) => {
                    let looks = match run.speeds.len() {
                        1 => String::new(),
                        n => format!(" in {n} loads"),
                    };
                    let speed = together(run);
                    format!("{} {speed}{looks} (context {})", run.lineup, run.context)
                }
            });
        }
        if let Some(best) = best {
            for run in self.runs.iter().filter(|run| run.lineup != lineup) {
                let champion = &self.runs[best];
                let (dear, cheap) = match run.lineup.cost() > champion.lineup.cost() {
                    true => (run, champion),
                    false => (champion, run),
                };
                if run.out.is_none() && short_of_context(dear, cheap) {
                    said.push(format!(
                        "{} leaves a context of {} tokens where {} leaves {}",
                        dear.lineup, dear.context, cheap.lineup, cheap.context
                    ));
                } else if let Some(found) = compare(dear, cheap).filter(|_| run.out.is_none()) {
                    said.push(format!("{} against {}: {}", dear.lineup, cheap.lineup, found.said));
                }
            }
        }
        let out_of = |at: &&usize| self.runs[**at].out.as_ref();
        let unloaded = open.iter().filter(|at| out_of(at).is_some_and(|out| !out.loaded()));
        let unloaded = unloaded.map(|at| self.runs[*at].lineup).collect();
        let no_room =
            !short.is_empty() || open.iter().any(|at| matches!(out_of(&at), Some(Out::NoRoom(_))));
        let open = open.iter().map(|at| self.runs[*at].lineup).collect();
        let said = format!("{}; measured in {took:.0} s", said.join("; "));
        Verdict { lineup, open, unloaded, no_room, said }
    }
}

/// A drafter whose form is being chosen.
struct Open {
    kind: Kind,
    candidates: Vec<Choice>,
    /// The one that is loaded or loaded next.
    at: usize,
    measured: Vec<(Choice, Measured)>,
}

/// The measurements of `run` as one.
fn together(run: &Run) -> Speed {
    Speed::together(&run.speeds)
}

/// How `dear` does against `cheap`; `None` where either was not measured, or too little.
fn compare(dear: &Run, cheap: &Run) -> Option<Against> {
    together(dear).against(&together(cheap))
}

/// Whether the VRAM `dear` takes leaves too short a context ([`USEFUL_CONTEXT`]) where `cheap`
/// leaves a longer one.
fn short_of_context(dear: &Run, cheap: &Run) -> bool {
    dear.context < cheap.context && dear.context < USEFUL_CONTEXT
}

#[cfg(test)]
mod tests;
