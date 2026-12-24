//! What a survey decides over made-up speeds, sizes and times. Nothing is loaded.

use std::collections::BTreeMap;

use ares_model::drafters::Level;

use super::*;
use crate::load::refuse;

const FILE: Choice = Choice::AsItIs;
const Q4: Choice = Choice::Level(Level::Q4);
const Q2: Choice = Choice::Level(Level::Q2);

const MTP: Lineup = Lineup { mtp: true, dflash: None };
const DFLASH: Lineup = Lineup { mtp: false, dflash: Some(Place::Head) };
const BOTH: Lineup = Lineup { mtp: true, dflash: Some(Place::Head) };
const NONE: Lineup = Lineup::NONE;
const OWN: Place = Place::Own((Backend::Cuda, 1));
const DFLASH_OWN: Lineup = Lineup { mtp: false, dflash: Some(OWN) };

/// A machine with a clock of its own, on which a lineup answers at a rate the test says.
struct Machine {
    begun: Instant,
    clock: Duration,
    /// Seconds of a load.
    load: f64,
    /// Tokens a second of each lineup, a round after the other (the last one stays).
    rates: Vec<(Lineup, Vec<f64>)>,
    /// How far the texts of one measurement are apart, as a share of the rate.
    noise: f64,
    /// The tokens of the smallest and of the whole measurement.
    tokens: (f64, f64),
    /// What the first measurement asked, which the others ask too.
    asked: Option<f64>,
    contexts: Vec<(Lineup, u32)>,
    /// The rate of the prompts of a lineup; the others read 1000 tokens a second.
    prompts: Vec<(Lineup, f64)>,
    /// The bytes of each form (as it is, Q4, Q2) of the two drafters, and the room there is.
    bytes: [[u64; 3]; 2],
    room: u64,
    /// The drafts of three each form gets right.
    right: [[f64; 3]; 2],
    chains: u64,
    dense: bool,
    /// What ends the bench: so many loads, and the measurement after them is stopped.
    stop_after: usize,
    /// The load whose failure is another program's, and the one with no room beside a model.
    others_at: usize,
    no_room_at: usize,
    /// The room beside another model, and what the model takes of it without drafters.
    beside: u64,
    trunk: u64,
    loads: usize,
    measured: BTreeMap<String, usize>,
    loaded: Option<(Lineup, Forms)>,
    done: Vec<String>,
    chosen: Vec<(Kind, Chosen)>,
    verdict: Option<Verdict>,
}

fn at(form: Choice) -> usize {
    [FILE, Q4, Q2].iter().position(|one| *one == form).unwrap()
}

impl Machine {
    fn new(rates: &[(Lineup, f64)]) -> Self {
        Self {
            begun: Instant::now(),
            clock: Duration::ZERO,
            load: 19.0,
            rates: rates.iter().map(|(lineup, rate)| (*lineup, vec![*rate])).collect(),
            noise: 0.01,
            tokens: (150.0, 1400.0),
            asked: None,
            contexts: Vec::new(),
            prompts: Vec::new(),
            bytes: [[3, 2, 1], [20, 10, 6]],
            room: 100,
            right: [[1.8, 1.8, 1.8], [1.9, 1.9, 1.9]],
            chains: 6000,
            dense: true,
            stop_after: usize::MAX,
            others_at: usize::MAX,
            no_room_at: usize::MAX,
            beside: u64::MAX,
            trunk: 0,
            loads: 0,
            measured: BTreeMap::new(),
            loaded: None,
            done: Vec::new(),
            chosen: Vec::new(),
            verdict: None,
        }
    }

    fn passes(&mut self, seconds: f64) {
        self.clock += Duration::from_secs_f64(seconds);
    }

    fn needs(&self, lineup: Lineup, forms: Forms) -> u64 {
        let of = |kind: Kind| self.bytes[kind as usize][at(forms.get(kind))];
        lineup.kinds().into_iter().map(of).sum()
    }

    fn verdict(&self) -> &Verdict {
        self.verdict.as_ref().expect("a verdict")
    }

    /// The measurements of speed, in their order.
    fn speeds(&self) -> Vec<&str> {
        self.done.iter().filter_map(|done| done.strip_prefix("speed ")).collect()
    }

    fn loads(&self) -> Vec<&str> {
        self.done.iter().filter_map(|done| done.strip_prefix("load ")).collect()
    }
}

impl Bench for Machine {
    fn now(&self) -> Instant {
        self.begun + self.clock
    }

    fn load(&mut self, lineup: Lineup, forms: Forms) -> Result<u32, LoadError> {
        self.loads += 1;
        self.loaded = None;
        let needs = self.trunk + self.needs(lineup, forms);
        if self.loads == self.no_room_at || needs > self.beside {
            return Err(LoadError::NoRoom("beside the other".into()));
        }
        if self.needs(lineup, forms) > self.room || self.loads == self.others_at {
            self.passes(0.5);
            return Err(refuse(format!("{lineup} is too large")));
        }
        self.passes(self.load);
        let of = |kind: &Kind| format!("{} {}", kind.name(), forms.get(*kind).name());
        let said: Vec<_> = lineup.kinds().iter().map(of).collect();
        self.done.push(format!("load {}", said.join(", ")));
        self.loaded = Some((lineup, forms));
        let context = self.contexts.iter().find(|(of, _)| *of == lineup);
        Ok(context.map_or(131_072, |(_, context)| *context))
    }

    fn blame(&mut self) -> Blame {
        match self.loads == self.others_at {
            true => Blame::Other("device 0 had less room".into()),
            false => Blame::Drafter,
        }
    }

    fn smaller(&mut self, lineup: Lineup, forms: Forms) -> Option<Forms> {
        let saved = |kind: &Kind| {
            let at = at(forms.get(*kind));
            (at < 2).then(|| {
                let bytes = self.bytes[*kind as usize];
                (bytes[at] - bytes[at + 1], *kind, [FILE, Q4, Q2][at + 1])
            })
        };
        let kinds = lineup.kinds();
        let (_, kind, form) = kinds.iter().filter_map(saved).max_by_key(|(saved, ..)| *saved)?;
        let mut forms = forms;
        forms.set(kind, form);
        Some(forms)
    }

    fn right(&mut self, kind: Kind, time: Duration) -> Result<Option<Measured>, LoadError> {
        if self.loads >= self.stop_after {
            return Ok(None);
        }
        let (lineup, forms) = self.loaded.expect("a model is loaded");
        assert!(lineup.has(kind));
        self.passes(12.0f64.min(time.as_secs_f64()));
        let form = forms.get(kind);
        self.done.push(format!("count {} {}", kind.name(), form.name()));
        // One draft of three, right so often.
        let accepted = self.chains as f64 * self.right[kind as usize][at(form)] / 3.0;
        Ok(Some(Measured {
            tested: [self.chains, 0, 0],
            accepted: [accepted as u64, 0, 0],
            texts: 8,
        }))
    }

    fn speed(
        &mut self,
        drafts: bool,
        asked: &mut Option<Asked>,
        time: Time,
    ) -> Result<Within, LoadError> {
        if self.loads >= self.stop_after {
            return Ok(Within::Stopped);
        }
        let (loaded, _) = self.loaded.expect("a model is loaded");
        let lineup = if drafts { loaded } else { NONE };
        assert!(drafts || self.dense || loaded == NONE);
        let round = self.measured.entry(lineup.to_string()).or_default();
        let rates = &self.rates.iter().find(|(of, _)| *of == lineup).expect("a rate").1;
        let rate = rates[(*round).min(rates.len() - 1)];
        *round += 1;
        self.done.push(format!("speed {lineup}"));
        let (share, most) = (time.share.as_secs_f64(), time.most.as_secs_f64());
        // The first asks as much as fits its share, the least of it for longer, and the others the
        // same.
        let first = (share * rate).min(self.tokens.1).max(self.tokens.0);
        let tokens = self.asked.unwrap_or(first);
        let takes = tokens / rate;
        let answered = (8.0 * most / takes) as usize;
        let late = takes > most + 1e-6;
        if late && (self.asked.is_none() || answered < 3) {
            self.passes(most);
            return Ok(Within::TooSlow("it did not end in its time".into()));
        }
        // One that is slower than the others counts by the texts it answered in its time.
        self.passes(takes.min(most));
        let texts = if late { answered } else { 8 };
        self.asked = Some(tokens);
        asked.get_or_insert(Asked::whole(Duration::from_secs_f64(takes)));
        // Up and down around the rate by the noise, another way for each measurement.
        let round = self.measured.values().sum::<usize>();
        let up = |text: usize| if (text * 7 + round * 3) % 5 < 2 { 1.5 } else { -1.0 };
        let decode = (0..texts).map(|text| (text, rate * (1.0 + self.noise * up(text)))).collect();
        let prompts = self.prompts.iter().find(|(of, _)| *of == lineup);
        let prompts = prompts.map_or(1000.0, |(_, rate)| *rate);
        let prompt = vec![prompts, prompts + 1.0, prompts - 1.0];
        Ok(Within::Speed(Speed { decode, prompt, short: Vec::new() }))
    }

    fn none_with_any(&self, context: u32) -> bool {
        self.dense && context >= USEFUL_CONTEXT
    }

    fn warms_up(&self) -> bool {
        !self.dense
    }

    fn stopped(&self) -> bool {
        self.loads >= self.stop_after
    }

    fn chosen(&mut self, kind: Kind, chosen: &Chosen) {
        self.chosen.push((kind, chosen.clone()));
    }

    fn decided(&mut self, verdict: &Verdict) {
        self.verdict = Some(verdict.clone());
    }
}

/// The forms chosen before: the block as it is, the DFlash drafter in Q4.
const FORMS: Forms = Forms { mtp: FILE, dflash: Q4 };

fn asks(lineups: &[Lineup], default: Lineup) -> Asks {
    let (lineups, open, fallbacks) = (lineups.to_vec(), Vec::new(), Vec::new());
    Asks { lineups, default, open, forms: FORMS, fallbacks, yields: false, beside: false }
}

/// [`asks`] of a load that names no drafters.
fn unnamed(lineups: &[Lineup], default: Lineup) -> Asks {
    Asks { fallbacks: vec![default, NONE], yields: true, ..asks(lineups, default) }
}

/// What a dense model with both drafters compares.
fn dense() -> Asks {
    unnamed(&[BOTH, MTP, NONE, DFLASH], MTP)
}

fn run(asks: &Asks, machine: &mut Machine) -> Found {
    survey(asks, machine).unwrap_or_else(|failed| panic!("{failed:?}"))
}

#[test]
fn a_lineup_is_read_as_it_is_said() {
    let all = [NONE, MTP, DFLASH, BOTH, DFLASH_OWN];
    let said = ["none", "mtp", "dflash", "mtp,dflash", "dflash on CUDA1"];
    for (lineup, said) in all.into_iter().zip(said) {
        assert_eq!(lineup.to_string(), said);
        assert_eq!(Lineup::read(said), Some(lineup));
    }
    for backend in [Backend::Hip, Backend::Vulkan] {
        let own = Lineup::of(&[Kind::Dflash], Place::Own((backend, 12)));
        assert_eq!(Lineup::read(&own.to_string()), Some(own));
    }
    for wrong in ["", "ngram", "dflash on", "dflash on CUDAx", "mtp, dflash"] {
        assert_eq!(Lineup::read(wrong), None, "{wrong}");
    }
}

/// The MTP block, the DFlash drafter, both and none: whichever is surely the fastest drafts, and it
/// is loaded at the end. None is measured on the load with the block.
#[test]
fn the_fastest_lineup_drafts() {
    let run_with = |both: f64, mtp: f64, dflash: f64, none: f64| {
        let rates = [(BOTH, both), (MTP, mtp), (DFLASH, dflash), (NONE, none)];
        let mut machine = Machine::new(&rates);
        let found = run(&dense(), &mut machine);
        assert_eq!(machine.loaded.unwrap().0, found.lineup, "it is what is loaded");
        assert_eq!(machine.verdict().lineup, found.lineup);
        assert_eq!(machine.verdict().open, [], "{}", machine.verdict().said);
        (found.lineup, machine)
    };
    let (lineup, machine) = run_with(110.0, 85.0, 75.0, 40.0);
    assert_eq!(lineup, BOTH);
    assert_eq!(machine.speeds(), ["mtp,dflash", "mtp", "none", "dflash"]);
    assert_eq!(machine.loads, 4, "three lineups and the last: {:?}", machine.loads());
    assert!(machine.verdict().said.contains("mtp,dflash against mtp: answers +29"));
    let (lineup, machine) = run_with(86.0, 85.0, 120.0, 40.0);
    assert_eq!(lineup, DFLASH);
    assert_eq!(machine.loads, 3, "it is loaded already");
    assert_eq!(run_with(60.0, 90.0, 50.0, 40.0).0, MTP);
    assert_eq!(run_with(30.0, 34.0, 31.0, 40.0).0, NONE, "none pays");
}

/// Both together take the VRAM of both: a gain within the noise goes to the one with less, and it
/// is not looked at again.
#[test]
fn a_gain_within_the_noise_goes_to_the_lineup_with_less() {
    let rates = [(BOTH, 81.0), (MTP, 80.0), (DFLASH, 80.5), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    assert_eq!(run(&dense(), &mut machine).lineup, MTP);
    assert_eq!(machine.speeds().len(), 4, "{:?}", machine.speeds());
    assert_eq!(machine.verdict().open, []);
}

/// A gain that every one of two looks says costs the prompts too much is told apart from one that
/// pays: another start does not measure it again.
#[test]
fn a_gain_that_costs_too_much_by_every_look_is_none() {
    let rates = [(DFLASH_OWN, 88.0), (DFLASH, 80.0)];
    for (prompts, lineup) in [(970.0, DFLASH), (990.0, DFLASH_OWN)] {
        let mut machine = Machine::new(&rates);
        (machine.dense, machine.prompts) = (false, vec![(DFLASH_OWN, prompts)]);
        assert_eq!(run(&asks(&[DFLASH_OWN, DFLASH], DFLASH), &mut machine).lineup, lineup);
        assert_eq!(machine.verdict().open, [], "{}", machine.verdict().said);
        assert!(machine.speeds().len() >= 3, "{:?}", machine.speeds());
    }
}

/// A sure gain that is small by one look is looked at again: two loads may be as far apart.
#[test]
fn a_small_gain_is_measured_again_before_it_counts() {
    let rates = [(BOTH, 86.0), (MTP, 80.0), (DFLASH, 60.0), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    assert_eq!(run(&dense(), &mut machine).lineup, BOTH);
    assert_eq!(machine.speeds().len(), 5, "{:?}", machine.speeds());
    assert!(["mtp", "mtp,dflash"].contains(machine.speeds().last().unwrap()));
    assert_eq!(machine.verdict().open, []);
    // The second look says the first was the machine's: the cheaper one stays.
    let mut machine = Machine::new(&rates);
    machine.rates[0].1 = vec![86.0, 79.0];
    machine.rates[1].1 = vec![80.0, 87.0];
    assert_eq!(run(&dense(), &mut machine).lineup, MTP, "{}", machine.verdict().said);
}

/// While two are not told apart and time is left they are measured again, each three times at the
/// most; what stays open is said, for a later start.
#[test]
fn what_is_not_told_apart_is_measured_again_and_then_left_open() {
    let rates = [(MTP, 90.0), (NONE, 80.0)];
    let mut machine = Machine::new(&rates);
    machine.noise = 0.15;
    machine.load = 5.0;
    (machine.dense, machine.tokens) = (false, (150.0, 800.0));
    let found = run(&asks(&[MTP, NONE], MTP), &mut machine);
    let looks = machine.speeds().len();
    assert!((4..=2 * ROUNDS).contains(&looks), "{:?}", machine.speeds());
    // In doubt the drafter drafts, as it did before.
    let open = &machine.verdict().open;
    assert_eq!((found.lineup, &open[..]), (MTP, &[NONE][..]), "{}", machine.verdict().said);
    // The next start compares those two alone.
    let mut again = Machine::new(&rates);
    let asks = asks(&[found.lineup, open[0]], found.lineup);
    again.dense = false;
    run(&asks, &mut again);
    assert!(again.speeds().iter().all(|lineup| ["mtp", "none"].contains(lineup)));
}

/// Of several drafters that are not told apart from none the default drafts, and where it is told
/// apart the one that likely gains the most; one that costs the prompts too much does not.
#[test]
fn in_doubt_between_drafters_and_none_a_likely_one_drafts() {
    let run_with = |mtp: f64, dflash: f64, prompts: f64| {
        let mut machine = Machine::new(&[(MTP, mtp), (DFLASH, dflash), (NONE, 80.0)]);
        (machine.noise, machine.load, machine.dense) = (0.2, 5.0, false);
        machine.prompts = vec![(DFLASH, prompts)];
        let lineup = run(&asks(&[MTP, DFLASH, NONE], MTP), &mut machine).lineup;
        assert_eq!(machine.verdict().lineup, lineup);
        assert!(!machine.verdict().open.contains(&lineup));
        lineup
    };
    assert_eq!(run_with(88.0, 90.0, 1000.0), MTP);
    assert_eq!(run_with(50.0, 90.0, 1000.0), DFLASH);
    assert_eq!(run_with(50.0, 90.0, 700.0), NONE);
}

/// A model that has the DFlash drafter alone (Muse Glimmer) drafts with it where it pays: one load.
#[test]
fn the_only_drafter_of_a_model_drafts_where_it_pays() {
    let only = asks(&[DFLASH, NONE], DFLASH);
    let mut machine = Machine::new(&[(DFLASH, 80.0), (NONE, 40.0)]);
    assert_eq!(run(&only, &mut machine).lineup, DFLASH);
    assert_eq!((machine.loads, machine.speeds().len()), (1, 2));
    let mut machine = Machine::new(&[(DFLASH, 36.0), (NONE, 40.0)]);
    assert_eq!(run(&only, &mut machine).lineup, NONE);
    assert_eq!(machine.loads(), ["dflash q4", ""], "the model without its drafter is loaded");
    // A mixture without it has more of its experts in VRAM, and is loaded to be measured.
    let mut machine = Machine::new(&[(DFLASH, 80.0), (NONE, 40.0)]);
    machine.dense = false;
    assert_eq!(run(&only, &mut machine).lineup, DFLASH);
    assert_eq!(machine.loads(), ["dflash q4", "", "dflash q4"]);
}

/// The VRAM of a drafter is judged with the context it takes: less than is of use, where the model
/// has it without, is no gain; a shorter one that is still of use is.
#[test]
fn a_drafter_that_leaves_no_useful_context_does_not_draft() {
    let only = asks(&[DFLASH, NONE], DFLASH);
    for (with, without, lineup) in [
        (20_000, 165_888, NONE),
        (70_000, 165_888, DFLASH),
        (32_768, 32_768, DFLASH),
        (20_000, 30_000, NONE),
    ] {
        let mut machine = Machine::new(&[(DFLASH, 80.0), (NONE, 40.0)]);
        machine.dense = false;
        machine.contexts = vec![(DFLASH, with), (NONE, without)];
        assert_eq!(run(&only, &mut machine).lineup, lineup, "{with} of {without}");
        assert_eq!(machine.verdict().open, []);
        let says = format!("dflash leaves a context of {with} tokens where none leaves {without}");
        assert_eq!(machine.verdict().said.contains(&says), lineup == NONE);
    }
    // Beside another model that is left open: alone there may be room for both.
    let mut machine = Machine::new(&[(DFLASH, 80.0), (NONE, 40.0)]);
    machine.contexts = vec![(DFLASH, 20_000), (NONE, 80_000)];
    let beside = Asks { beside: true, ..only.clone() };
    assert_eq!(run(&beside, &mut machine).lineup, NONE);
    let verdict = machine.verdict();
    assert_eq!((&verdict.open[..], verdict.no_room), (&[DFLASH][..], true));
    assert_eq!(verdict.unloaded, []);
    // A dense model is measured without drafts on the load with its drafter, but where that leaves
    // no useful context: the model is loaded alone to say what context it has.
    let mut machine = Machine::new(&[(DFLASH, 105.0), (NONE, 35.0)]);
    machine.contexts = vec![(DFLASH, 4096), (NONE, 165_888)];
    assert_eq!(run(&only, &mut machine).lineup, NONE, "{}", machine.verdict().said);
    assert_eq!(machine.loads(), ["dflash q4", ""]);
}

/// The drafters are loaded together to choose their forms, so one load tells of both; then their
/// speeds are compared.
#[test]
fn the_forms_of_both_drafters_are_chosen_in_the_same_loads() {
    let mut asks = dense();
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4]), (Kind::Dflash, vec![Q4, Q2])];
    let rates = [(BOTH, 110.0), (MTP, 85.0), (DFLASH, 75.0), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    machine.right = [[1.8, 1.8, 1.2], [1.9, 1.9, 1.9]];
    let found = run(&asks, &mut machine);
    let begins = [
        "load mtp file, dflash q4",
        "count mtp file",
        "count dflash q4",
        "load mtp q2, dflash q2",
        "count mtp q2",
        "count dflash q2",
        "load mtp q4, dflash q2",
        "count mtp q4",
        "speed mtp,dflash",
        "load mtp q4",
    ];
    assert_eq!(machine.done[..begins.len()], begins);
    assert_eq!(found.lineup, BOTH);
    assert_eq!((found.forms.mtp, found.forms.dflash), (Q4, Q2));
    assert!(machine.chosen.iter().all(|(_, chosen)| chosen.how == How::Decided));
}

/// A drafter that does not fit is loaded in the next smaller form, the larger drafter first; that
/// says which lineup drafts as the others do. One no form of which fits is out, and the others are
/// compared.
#[test]
fn a_drafter_that_does_not_fit_is_loaded_smaller_and_one_that_never_fits_is_out() {
    let rates = [(BOTH, 110.0), (MTP, 85.0), (DFLASH, 75.0), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    machine.room = 10;
    let found = run(&dense(), &mut machine);
    assert_eq!((found.lineup, found.forms), (BOTH, Forms { mtp: FILE, dflash: Q2 }));
    let (why, blame) = found.shrunk.expect("smaller than chosen");
    assert_eq!((why.as_str(), blame), ("mtp,dflash is too large", Blame::Drafter));
    assert!(machine.loads().contains(&"dflash q4"), "alone it fits as chosen");

    // Both do not fit in any form, the block alone does.
    let mut machine = Machine::new(&rates);
    machine.room = 4;
    let found = run(&dense(), &mut machine);
    assert_eq!((found.lineup, found.shrunk), (MTP, None));
    assert_eq!(machine.verdict().open, [BOTH, DFLASH], "tried again at the next start");
    assert!(machine.verdict().said.contains("mtp,dflash: it does not load"));

    // The model alone is left: nothing is measured.
    let mut machine = Machine::new(&[(DFLASH, 80.0), (NONE, 40.0)]);
    machine.room = 5;
    assert_eq!(run(&asks(&[DFLASH, NONE], DFLASH), &mut machine).lineup, NONE);
    assert_eq!((machine.speeds().len(), machine.loads()), (0, vec![""]));

    // Nothing loads, the model alone neither: that says nothing of its drafters.
    let mut machine = Machine::new(&rates);
    (machine.room, machine.others_at) = (0, 9);
    survey(&asks(&[DFLASH, NONE], DFLASH), &mut machine).unwrap();
    assert_eq!(machine.verdict().lineup, NONE);
    let mut machine = Machine::new(&rates);
    (machine.room, machine.others_at) = (0, 3);
    survey(&asks(&[DFLASH, NONE], DFLASH), &mut machine).unwrap_err();
    assert_eq!(machine.verdict, None);

    // Other programs took the memory: it is looked at again at the next start.
    let mut machine = Machine::new(&rates);
    (machine.room, machine.others_at) = (4, 1);
    run(&dense(), &mut machine);
    assert!(machine.verdict().said.contains("which says nothing of it"));
    assert_eq!(machine.verdict().open, [BOTH, DFLASH], "{}", machine.verdict().said);

    // The model alone fails to load, where it did with its drafters: the others are compared.
    let mut machine = Machine::new(&rates);
    (machine.dense, machine.others_at) = (false, 4);
    assert_eq!(run(&asks(&[BOTH, MTP, DFLASH, NONE], MTP), &mut machine).lineup, BOTH);
    assert_eq!(machine.verdict().open, [NONE], "{}", machine.verdict().said);

    // Named alone, the first failure of the only lineup is returned.
    let mut machine = Machine::new(&rates);
    machine.room = 0;
    let failed = survey(&asks(&[BOTH], BOTH), &mut machine).unwrap_err();
    let Failed::NoForm(lineup, error, blame) = failed else { panic!("{failed:?}") };
    assert_eq!((lineup, blame), (BOTH, Blame::Drafter));
    assert!(error.to_string().contains("too large"));
    assert_eq!(machine.loads, 4, "every form, no more than once");
}

/// Beside another model a lineup nobody named that has no room is out, and the others are compared;
/// where the model alone has none either, that is passed on.
#[test]
fn a_lineup_with_no_room_beside_a_model_is_out_of_the_comparison() {
    let rates = [(BOTH, 110.0), (MTP, 85.0), (DFLASH, 75.0), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    machine.beside = 5;
    assert_eq!(run(&dense(), &mut machine).lineup, MTP);
    let verdict = machine.verdict();
    assert_eq!((&verdict.open, &verdict.unloaded), (&vec![BOTH, DFLASH], &vec![BOTH, DFLASH]));
    assert!(verdict.no_room && verdict.said.contains("no room beside the other models"));
    assert_eq!(machine.speeds(), ["mtp", "none"]);
    // Muse Glimmer: its one drafter has no room, and the model has.
    let mut machine = Machine::new(&rates);
    machine.beside = 5;
    assert_eq!(run(&unnamed(&[DFLASH, NONE], DFLASH), &mut machine).lineup, NONE);
    assert_eq!((machine.speeds().len(), machine.verdict().no_room), (0, true));
    // While the forms are chosen too.
    let mut machine = Machine::new(&rates);
    machine.beside = 5;
    let mut open = dense();
    open.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4]), (Kind::Dflash, vec![Q4, Q2])];
    assert_eq!(run(&open, &mut machine).lineup, MTP);
    let chosen: Vec<Kind> = machine.chosen.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(chosen, [Kind::Mtp], "nothing is said of the other");
    let mut machine = Machine::new(&rates);
    (machine.beside, machine.trunk) = (5, 6);
    let failed = survey(&dense(), &mut machine).unwrap_err();
    assert!(matches!(failed, Failed::Load(LoadError::NoRoom(_))), "{failed:?}");
    assert_eq!(machine.verdict, None);
}

/// A lineup that was chosen before and does not load gives way to the default and then to none, and
/// says so; its own failure on a device of its own says nothing of it.
#[test]
fn what_was_chosen_gives_way_to_its_fallbacks() {
    let kept = Asks { fallbacks: vec![MTP, NONE], ..unnamed(&[BOTH], BOTH) };
    for (room, lineup, gave) in [(100, BOTH, 0), (4, MTP, 1), (0, NONE, 2)] {
        let mut machine = Machine::new(&[]);
        machine.room = room;
        let found = run(&kept, &mut machine);
        assert_eq!((found.lineup, found.gave_way.len()), (lineup, gave));
        assert!(found.gave_way.iter().all(|gave| gave.blame == Some(Blame::Drafter)));
    }
    let mut machine = Machine::new(&[]);
    machine.beside = 4;
    let found = run(&kept, &mut machine);
    assert_eq!((found.lineup, &found.gave_way[0].blame), (MTP, &None));
    // Its form was still to be chosen.
    let mut open = kept.clone();
    open.open = vec![(Kind::Dflash, vec![Q4, Q2])];
    let mut machine = Machine::new(&[]);
    machine.room = 4;
    let found = run(&open, &mut machine);
    assert_eq!((found.lineup, found.gave_way.len(), machine.chosen.len()), (MTP, 1, 0));
}

/// A load that takes all of the time leaves none to count in, which says nothing of the drafter: its
/// form is late, not "nothing was drafted".
#[test]
fn a_load_that_takes_all_of_the_time_leaves_the_form_late() {
    let mut asks = dense();
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4]), (Kind::Dflash, vec![Q4, Q2])];
    for load in [76.0, 80.0, 100.0] {
        let mut machine = Machine::new(&[(BOTH, 96.0), (MTP, 90.0), (DFLASH, 88.0), (NONE, 40.0)]);
        machine.load = load;
        run(&asks, &mut machine);
        assert_eq!(machine.chosen.len(), 2);
        for (kind, chosen) in &machine.chosen {
            let How::Late(why) = &chosen.how else { panic!("{load}, {kind:?}: {chosen:?}") };
            assert!(why.contains(&format!("a load takes {load:.0} s")), "{why}");
        }
        assert!(!machine.done.iter().any(|done| done.starts_with("count")));
    }
    // Nothing drafted in a short time says as little.
    let mut machine = Machine::new(&[(BOTH, 96.0), (MTP, 90.0), (DFLASH, 88.0), (NONE, 40.0)]);
    (machine.load, machine.chains) = (40.0, 0);
    run(&asks, &mut machine);
    assert!(matches!(machine.chosen[0].1.how, How::Late(_)), "{:?}", machine.chosen);
}

/// While the form of one drafter is chosen the other stays in the smaller form it was loaded in.
#[test]
fn another_form_is_loaded_beside_what_fits() {
    let mut asks = dense();
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4])];
    let mut machine = Machine::new(&[(BOTH, 110.0), (MTP, 85.0), (DFLASH, 75.0), (NONE, 40.0)]);
    machine.room = 10;
    run(&asks, &mut machine);
    assert_eq!(machine.loads()[..2], ["mtp file, dflash q2", "mtp q2, dflash q2"]);
    assert_eq!(machine.chosen[0].1.how, How::Decided);
}

/// A drafter whose first form does not fit is taken in the one that does, without a comparison.
#[test]
fn a_form_that_fits_alone_is_not_compared() {
    let mut asks = asks(&[MTP], MTP);
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4])];
    let mut machine = Machine::new(&[]);
    machine.room = 2;
    let found = run(&asks, &mut machine);
    assert_eq!(
        found,
        Found {
            lineup: MTP,
            forms: Forms { mtp: Q4, ..FORMS },
            shrunk: None,
            gave_way: Vec::new(),
            undecided: None
        }
    );
    let [(Kind::Mtp, chosen)] = machine.chosen.as_slice() else { panic!("{:?}", machine.chosen) };
    let How::Undecided(why, Blame::Drafter) = &chosen.how else { panic!("{chosen:?}") };
    assert!(why.starts_with("the drafter as it is does not load: "), "{why}");
}

/// The DFlash drafter of a mixture is measured on the free device first, then beside the head.
#[test]
fn the_drafter_goes_to_the_free_device_where_that_is_faster() {
    let lineups = [BOTH, MTP, DFLASH_OWN, NONE, DFLASH];
    let run_with = |own: f64, beside: f64, both: f64| {
        let rates = [(BOTH, both), (MTP, 60.0), (NONE, 50.0), (DFLASH_OWN, own), (DFLASH, beside)];
        let mut machine = Machine::new(&rates);
        machine.dense = false;
        let lineup = run(&asks(&lineups, MTP), &mut machine).lineup;
        let first = ["mtp,dflash", "mtp", "dflash on CUDA1", "none", "dflash"];
        assert_eq!(machine.speeds()[..5], first);
        lineup
    };
    assert_eq!(run_with(100.0, 75.0, 70.0), DFLASH_OWN);
    assert_eq!(run_with(80.0, 100.0, 70.0), DFLASH, "beside the head it is faster");
    assert_eq!(run_with(100.0, 75.0, 130.0), BOTH);
    assert_eq!(run_with(40.0, 45.0, 55.0), MTP);
    // Named, its place is all that is compared; beside the head stands without a clear gain.
    let named = asks(&[DFLASH_OWN, DFLASH], DFLASH);
    for (own, beside, lineup) in [(90.0, 60.0, DFLASH_OWN), (61.0, 60.0, DFLASH)] {
        let mut machine = Machine::new(&[(DFLASH_OWN, own), (DFLASH, beside)]);
        machine.dense = false;
        assert_eq!(run(&named, &mut machine).lineup, lineup);
    }
}

/// Flash-Next's first load (2026-12-23): the first lineups are measured while the experts still come
/// from the drive, and lose to what is measured after them. They are measured again on the warm
/// machine, which alone counts then.
#[test]
fn what_lost_on_a_cold_machine_is_measured_again_on_a_warm_one() {
    let lineups = asks(&[BOTH, MTP, DFLASH, NONE], MTP);
    let cold = |warm: [f64; 4]| {
        let mut machine = Machine::new(&[(BOTH, 26.0), (MTP, 36.0), (DFLASH, 46.0), (NONE, 50.0)]);
        (machine.dense, machine.load) = (false, 10.0);
        for ((_, rates), warm) in machine.rates.iter_mut().zip(warm) {
            rates.push(warm);
        }
        machine
    };
    let mut machine = cold([40.0, 70.0, 46.0, 50.0]);
    assert_eq!(run(&lineups, &mut machine).lineup, MTP, "{}", machine.verdict().said);
    assert_eq!(machine.speeds()[..4], ["mtp,dflash", "mtp", "dflash", "none"]);
    assert!(machine.speeds()[4..].contains(&"mtp"), "{:?}", machine.speeds());
    // As slow on the warm machine: none drafts, and that is told apart.
    let mut machine = cold([27.0, 37.0, 46.0, 50.0]);
    assert_eq!(run(&lineups, &mut machine).lineup, NONE, "{}", machine.verdict().said);
    assert_eq!(machine.verdict().open, [], "{}", machine.verdict().said);
    let mut looks = machine.speeds()[4..].to_vec();
    looks.sort_unstable();
    assert_eq!(looks, ["dflash", "mtp", "mtp,dflash"]);
}

/// All of it ends within its limit after the first load, however long a load takes and however slow
/// the model is, and something is loaded.
#[test]
fn everything_measured_ends_within_one_limit() {
    let mut cut = 0;
    for load in [1.0, 5.0, 19.0, 45.0, 70.0, 100.0, 150.0, 230.0, 400.0, 900.0] {
        for slow in [1.0, 0.3, 0.1, 0.02] {
            for dense_model in [true, false] {
                let rates = [(BOTH, 96.0), (MTP, 90.0), (DFLASH, 88.0), (NONE, 40.0)];
                let mut machine = Machine::new(&rates.map(|(l, rate)| (l, rate * slow)));
                (machine.load, machine.dense, machine.noise) = (load, dense_model, 0.08);
                let mut asks = dense();
                asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4]), (Kind::Dflash, vec![Q4, Q2])];
                machine.right = [[1.8, 1.7, 1.2], [1.9, 1.9, 1.2]];
                let found = run(&asks, &mut machine);
                let took = machine.clock.as_secs_f64() - load;
                let limit = LIMIT.as_secs_f64();
                // Where not even a second load fits, the model is served as it was loaded, or
                // loaded once more with what stands.
                let most = if load * 2.0 < limit { limit } else { limit + load };
                assert!(took <= most + 1.0, "{load} s a load, {slow}: {took:.0} s");
                assert_eq!(machine.loaded.unwrap().0, found.lineup);
                cut += usize::from(!machine.verdict().open.is_empty());
            }
        }
    }
    assert!(cut > 5, "a slow machine leaves lineups open: {cut}");
}

/// A lineup there was no time for is left open, and the default stands where nothing was compared.
#[test]
fn what_there_was_no_time_for_is_left_open() {
    let rates = [(BOTH, 120.0), (MTP, 80.0), (DFLASH, 60.0), (NONE, 40.0)];
    let mut machine = Machine::new(&rates);
    machine.load = 155.0;
    let found = run(&dense(), &mut machine);
    assert!(machine.speeds().len() < 4, "{:?}", machine.speeds());
    assert_eq!(found.lineup, BOTH, "{}", machine.verdict().said);
    assert!(machine.verdict().open.contains(&DFLASH));
    assert!(machine.verdict().said.contains("dflash was not measured"));
    let mut machine = Machine::new(&rates);
    machine.load = 240.0;
    assert_eq!(run(&dense(), &mut machine).lineup, MTP, "{}", machine.verdict().said);
    assert_eq!(machine.verdict().open.len(), 3);
    // Forms there was no time for: the first form stands, and is said to be late.
    let mut asks = asks(&[MTP], MTP);
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4])];
    let mut machine = Machine::new(&[]);
    machine.load = 260.0;
    assert_eq!(run(&asks, &mut machine).forms.mtp, FILE);
    assert!(matches!(machine.chosen[0].1.how, How::Late(_)), "{:?}", machine.chosen);
}

/// Flash-Next with 8 GiB of RAM (2026-12-23): some tokens a second, loads of half a minute. The
/// least that is asked takes longer than its share of the time, and still two lineups and more are
/// compared; the others wait for the next start.
#[test]
fn a_slow_model_is_measured_by_the_least_that_is_asked() {
    let rates = [(BOTH, 6.0), (MTP, 5.0), (DFLASH, 4.0), (NONE, 3.0)];
    let mut machine = Machine::new(&rates);
    (machine.load, machine.dense, machine.tokens) = (30.0, false, (250.0, 1400.0));
    let found = run(&asks(&[BOTH, MTP, DFLASH, NONE], MTP), &mut machine);
    assert!(machine.speeds().len() >= 3, "{:?}", machine.speeds());
    assert_eq!(found.lineup, BOTH, "{}", machine.verdict().said);
}

/// A model that does not end the least of it keeps its default, for good.
#[test]
fn a_model_too_slow_to_measure_keeps_the_default() {
    let mut machine = Machine::new(&[(BOTH, 1.0), (MTP, 1.0), (DFLASH, 1.0), (NONE, 1.0)]);
    machine.tokens = (2000.0, 9000.0);
    assert_eq!(run(&dense(), &mut machine).lineup, MTP);
    assert_eq!(machine.verdict().open, []);
    assert!(machine.verdict().said.starts_with("given up with mtp,dflash: it did not end"));
}

/// A stop ends it with what is loaded, and nothing is decided; a lack of room beside another model
/// is passed on where the drafters were named.
#[test]
fn a_stop_and_a_lack_of_room_decide_nothing() {
    let named = asks(&dense().lineups, MTP);
    let rates = [(BOTH, 110.0), (MTP, 85.0), (DFLASH, 75.0), (NONE, 40.0)];
    for stop_after in 1..=3 {
        let mut machine = Machine::new(&rates);
        machine.stop_after = stop_after;
        let found = run(&dense(), &mut machine);
        assert_eq!((machine.loads, &machine.verdict), (stop_after, &None));
        assert_eq!(machine.loaded.unwrap().0, found.lineup);
    }
    let mut asks = dense();
    asks.open = vec![(Kind::Mtp, vec![FILE, Q2, Q4])];
    let mut machine = Machine::new(&rates);
    machine.stop_after = 1;
    assert_eq!(run(&asks, &mut machine).lineup, BOTH);
    assert_eq!(machine.chosen[0].1.how, How::Stopped);
    for no_room_at in 1..=4 {
        let mut machine = Machine::new(&rates);
        machine.no_room_at = no_room_at;
        let failed = survey(&named, &mut machine).unwrap_err();
        assert!(matches!(failed, Failed::Load(LoadError::NoRoom(_))), "{failed:?}");
        // The last of them loads what was decided, which stays.
        assert_eq!(machine.verdict.is_some(), no_room_at == 4);
    }
}
