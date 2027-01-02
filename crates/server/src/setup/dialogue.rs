//! The dialogue of `ares setup`: two questions (the model, its quant), a confirmation, the download,
//! one load, and the name of the preset. Every question has a default, so that Enter alone serves
//! what Ares recommends.

use std::path::{Path, PathBuf};

use ares_core::units::Bytes;
use ares_hub::{Named, Quant, Single};

use super::{Offer, Options, Steps, Survey, Terminal, preset};
use crate::options::{self, ModelOptions};
use crate::recommend::{self, View};

/// Why setup ended without a preset. What it said of it is written already.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ended {
    /// The input ended.
    Input,
    /// The answer to "Go on?" was no.
    Declined,
    /// Ares runs no model on this machine.
    Machine,
    /// The download or the load failed.
    Failed,
}

/// Asks, fetches, loads once and writes the preset; returns its path.
pub fn run(
    options: &Options,
    terminal: &mut dyn Terminal,
    steps: &mut dyn Steps,
) -> Result<PathBuf, Ended> {
    let mut model = ModelOptions::default();
    for (flag, value) in &options.given {
        // The command line took them already.
        let _ = options::set(&mut model, flag, value);
    }
    let survey = steps.survey(&model.load);
    terminal.write("ares setup: this machine has\n");
    for line in &survey.machine {
        terminal.write(&format!("{line}\n"));
    }
    if let Some(why) = &survey.refused {
        terminal.write(&format!("Ares runs no model here: {why}\n"));
        return Err(Ended::Machine);
    }
    if !survey.models.iter().any(runs_here) {
        for offer in &survey.models {
            let title = offer.named.title;
            terminal.write(&format!("{title} does not run here: {}\n", offer.recommendation.why));
        }
        return Err(Ended::Machine);
    }

    let (offer, quant) = choose(terminal, &survey)?;
    let named = offer.named;
    // As the preset will say it.
    let dir = survey.dir.display().to_string();
    let drafters = preset::drafters(named).map(|drafters| ("--drafters", drafters));
    for (flag, value) in [("--model", named.name), ("--quant", quant.name), ("--models-dir", &dir)]
        .into_iter()
        .chain(drafters)
    {
        options::set(&mut model, flag, value).map_err(|_| Ended::Machine)?;
    }

    terminal.write(&plan(&survey, offer, quant));
    if !yes(terminal, "Go on? [Y/n] ")? {
        terminal.write("Nothing was fetched or written.\n");
        return Err(Ended::Declined);
    }

    terminal
        .write("Fetching. Ctrl-C stops it and keeps what came: ares setup goes on from there.\n");
    let fetched = steps.fetch(&model, &mut |text| terminal.write(text));
    if let Err(why) = fetched {
        terminal.write(&format!(
            "The download did not end: {why}\nWhat came of it is kept in {}, and ares setup goes \
             on from there.\n",
            survey.dir.display()
        ));
        return Err(Ended::Failed);
    }
    terminal.write(&match named.drafts_by_default() {
        true => format!(
            "Loading it once to choose what drafts and to see that it runs (this first load \
             measures its drafters, for at most {} minutes) ...\n",
            crate::load::DRAFTERS_LIMIT.as_secs() / 60
        ),
        false => "Loading it once to see that it runs ...\n".to_owned(),
    });
    match steps.load(&model) {
        Ok(_) if !named.drafts_by_default() => {
            terminal.write(&if named.mtp.is_some() {
                "  no drafter (--drafters mtp drafts with the model's MTP block)\n".to_owned()
            } else {
                format!("  no drafter ({})\n", no_block(named))
            });
        }
        Ok(chosen) if chosen.is_empty() => {
            terminal.write("  the drafters: as chosen before\n");
        }
        Ok(chosen) => {
            for line in chosen {
                terminal.write(&format!("  drafter {line}\n"));
            }
        }
        Err(why) => {
            let log = options.log.as_ref().map(|log| format!(" ({})", log.display()));
            terminal.write(&format!(
                "The load failed: {why}\nThe files stay in {}; the log{} says more. No preset was \
                 written.\n",
                survey.dir.display(),
                log.unwrap_or_default()
            ));
            return Err(Ended::Failed);
        }
    }

    let header = format!("written by ares setup, {}, {}", crate::BUILD_INFO, steps.today());
    let text = preset::text(&header, &survey.dir, named, quant, &options.given);
    let path = place(terminal, &steps.here(), &text)?;
    let vram = options.vram.as_ref().map(|vram| format!(" --vram {vram}"));
    terminal.write(&format!(
        "Wrote {}. Serve it with\n  ares --models-preset {}{}\n",
        path.display(),
        preset::quoted(&path),
        vram.unwrap_or_default()
    ));
    if let Ok(false) = recommend::is_dense(named) {
        terminal.write(SECOND_DRIVE);
    }
    Ok(path)
}

/// What a machine with another drive can do for a mixture, which setup does not ask for.
const SECOND_DRIVE: &str = "\
Another SSD in this machine makes it faster where experts are read from the drive: add
  model-copy = <a directory on that SSD>
to the model's section, and Ares copies there itself what it reads while it runs.
";

/// One answer of a list: a download that was begun, or a model.
enum Entry<'a> {
    Begun(&'a Offer, &'static Quant, u64),
    Model(&'a Offer),
}

/// Asks for the model and its quant.
fn choose<'a>(
    terminal: &mut dyn Terminal,
    survey: &'a Survey,
) -> Result<(&'a Offer, &'static Quant), Ended> {
    let mut entries = Vec::new();
    for offer in &survey.models {
        for (name, have) in &offer.begun {
            if let Some(quant) = offer.named.quant(name) {
                entries.push(Entry::Begun(offer, quant, *have));
            }
        }
    }
    entries.extend(survey.models.iter().map(Entry::Model));

    let mut text = String::from("\nWhich model?\n");
    let width = survey.models.iter().map(|offer| offer.named.title.len()).max().unwrap_or(0);
    for (at, entry) in entries.iter().enumerate() {
        let number = at + 1;
        match entry {
            Entry::Begun(offer, quant, have) => {
                text += &format!(
                    "  {number}  go on with {} {}: {} of {} are there\n",
                    offer.named.title,
                    quant.name,
                    Bytes(*have),
                    Bytes(quant.bytes())
                );
                if let Err(why) = begun_runs(offer, quant) {
                    text += &format!("     but it does not run here: {why}\n");
                }
            }
            Entry::Model(offer) => {
                let named = offer.named;
                let found = &offer.recommendation;
                text += &format!(
                    "  {number}  {:width$}  {}; licence {} ({})\n",
                    named.title,
                    kind(named),
                    named.licence.name,
                    named.licence.link
                );
                let said = match found.quant {
                    Some(quant) => format!("recommended here: {quant}"),
                    None if !runs_here(offer) => format!("does not run here: {}", found.why),
                    None => format!("no quant is recommended here: {}", found.why),
                };
                text += &format!("     {:width$}  {said}\n", "");
            }
        }
    }
    terminal.write(&text);
    // Enter is the first answer that runs here: a begun download that would, else a model.
    let default = entries.iter().position(|entry| match entry {
        Entry::Begun(offer, quant, _) => begun_runs(offer, quant).is_ok(),
        Entry::Model(offer) => runs_here(offer),
    });
    loop {
        let at = number(terminal, "Model", entries.len(), default)?;
        match &entries[at] {
            Entry::Begun(offer, quant, _) => match begun_runs(offer, quant) {
                Ok(()) => return Ok((*offer, *quant)),
                Err(why) => terminal.write(&format!("{why}. Choose another.\n")),
            },
            Entry::Model(offer) if !runs_here(offer) => terminal.write(&format!(
                "{} does not run here: {}. Choose another.\n",
                offer.named.title, offer.recommendation.why
            )),
            Entry::Model(offer) => return Ok((offer, quant(terminal, offer)?)),
        }
    }
}

/// Whether the quant of a begun download runs here, by the plan, as a quant chosen in the list would.
fn begun_runs(offer: &Offer, quant: &Quant) -> Result<(), String> {
    match offer.recommendation.quants.iter().find(|view| view.quant == quant.name) {
        Some(view) => runs(view),
        None => {
            Err(format!("{} {} was not judged for this machine", offer.named.title, quant.name))
        }
    }
}

/// Whether a quant of the model runs here, by the plan.
fn runs_here(offer: &Offer) -> bool {
    offer.recommendation.quants.iter().any(|view| runs(view).is_ok())
}

/// What a model is, in a few words, by the pipeline it runs on.
fn kind(named: &Named) -> &'static str {
    match recommend::is_dense(named) {
        Ok(true) => "dense, all of it in VRAM",
        Ok(false) => "a mixture of experts in VRAM, RAM and on the drive",
        Err(_) => "a model this build does not run",
    }
}

/// Asks for the quant of `offer`, with what each would be here.
fn quant(terminal: &mut dyn Terminal, offer: &Offer) -> Result<&'static Quant, Ended> {
    let named = offer.named;
    let views = &offer.recommendation.quants;
    let recommended = offer.recommendation.quant;
    let width = views.iter().map(|view| view.quant.len()).max().unwrap_or(0);
    // The heads stand over the column of the sizes and the one of what each would be here.
    let mut text = format!(
        "\nWhich quant of {}?\n{:>pad$}   here\n",
        named.title,
        "download",
        pad = 2 + 2 + 2 + width + 2 + 10
    );
    for (at, view) in views.iter().enumerate() {
        let size = match offer.here.contains(&view.quant) {
            true => "here".to_owned(),
            false => Bytes(view.download_bytes).to_string(),
        };
        let mark = if Some(view.quant) == recommended { "   <- recommended" } else { "" };
        text +=
            &format!("  {:>2}  {:width$}  {size:>10}   {}{mark}\n", at + 1, view.quant, view.text);
    }
    if let Some(why) = recommended.map(|_| &offer.recommendation.why) {
        text += &format!("Recommended: {why}.\n");
    }
    terminal.write(&text);
    let default = recommended.and_then(|name| views.iter().position(|view| view.quant == name));
    loop {
        let at = number(terminal, "Quant", views.len(), default)?;
        let view = &views[at];
        match runs(view) {
            Ok(()) => return named.quant(view.quant).ok_or(Ended::Machine),
            Err(why) => terminal.write(&format!("{why}. Choose another.\n")),
        }
    }
}

/// Whether a quant runs here, by the plan.
fn runs(view: &View) -> Result<(), String> {
    match (&view.refused, view.fits) {
        (Some(why), _) => Err(format!("Ares does not load {}: {why}", view.quant)),
        (None, false) => Err(format!("{} {}", view.quant, view.text)),
        (None, true) => Ok(()),
    }
}

/// Why the table has no MTP block of `named`: Ares runs none of its architecture yet, or the model
/// has none.
fn no_block(named: &Named) -> String {
    match ares_model::architectures::named(named.architecture) {
        Some(architecture) => architecture.described_block(),
        None => "this model has no MTP block".to_owned(),
    }
}

/// What will be fetched, from where and to where, and the drafters.
fn plan(survey: &Survey, offer: &Offer, quant: &Quant) -> String {
    let named = offer.named;
    let mut text = String::from("\n");
    if offer.here.contains(&quant.name) {
        text += &format!("{} {} is there: nothing of it is fetched.\n", named.title, quant.name);
    } else {
        text += "Ares will fetch from https://huggingface.co (sha256 checked):\n";
        let revision = &named.source.revision[..8];
        for file in quant.files {
            text += &format!(
                "  {} @ {revision}   {}   {}\n",
                named.source.repository,
                file.path,
                Bytes(file.bytes)
            );
        }
        if let Some((_, have)) = offer.begun.iter().find(|(name, _)| *name == quant.name) {
            text +=
                &format!("  ({} of it are there; the download goes on from them)\n", Bytes(*have));
        }
    }
    let carried = named.tensors(quant, false).iter().any(|tensor| tensor.name.contains(".nextn."));
    text += &match (carried, &named.mtp, &named.dflash) {
        (true, _, _) => {
            "  the drafter: the MTP block of that file, written in Q4 and in Q2 (one is kept)\n"
                .to_owned()
        }
        (false, Some(mtp), _) => format!(
            "  the drafter: {} of {} ({}), where it is not there, written in Q4 and in Q2; the \
             download is deleted and one of the two is kept\n",
            mtp.file.path,
            mtp.source.repository,
            Bytes(mtp.file.bytes)
        ),
        (false, None, Some(dflash)) => format!(
            "  the drafter: {}. The first load measures whether it pays\n",
            dflash_file(dflash)
        ),
        (false, None, None) => format!("  no drafter: {}\n", no_block(named)),
    };
    if let (true, Some(dflash)) = (carried || named.mtp.is_some(), &named.dflash) {
        text += &format!(
            "  a second drafter: {}. The first load measures which drafts fastest\n",
            dflash_file(dflash)
        );
    }
    let free = survey.free.map(|free| format!(" ({} free)", Bytes(free)));
    text += &format!(
        "into {}{}. The model's licence is {} ({}). Nothing else is sent or fetched.\n",
        survey.dir.display(),
        free.unwrap_or_default(),
        named.licence.name,
        named.licence.link
    );
    text
}

/// The DFlash2 drafter's file in the plan, from where and how large.
fn dflash_file(dflash: &Single) -> String {
    format!(
        "{} of {} ({}), where it is not there",
        dflash.file.path,
        dflash.source.repository,
        Bytes(dflash.file.bytes)
    )
}

/// A line, or the end of setup when the input ended.
fn line(terminal: &mut dyn Terminal) -> Result<String, Ended> {
    match terminal.line() {
        Some(line) => Ok(line.trim().to_owned()),
        None => {
            terminal.write("\nThe input ended: no preset was written.\n");
            Err(Ended::Input)
        }
    }
}

/// A number from 1 to `count`, as an index; Enter is `default`.
fn number(
    terminal: &mut dyn Terminal,
    what: &str,
    count: usize,
    default: Option<usize>,
) -> Result<usize, Ended> {
    loop {
        match default {
            Some(at) => terminal.write(&format!("{what} [{}]: ", at + 1)),
            None => terminal.write(&format!("{what}: ")),
        }
        let answer = line(terminal)?;
        match (answer.as_str(), default) {
            ("", Some(at)) => return Ok(at),
            (text, _) => match text.parse::<usize>() {
                Ok(n) if (1..=count).contains(&n) => return Ok(n - 1),
                _ => terminal.write(&format!("Answer with a number from 1 to {count}.\n")),
            },
        }
    }
}

/// Yes or no; Enter is yes.
fn yes(terminal: &mut dyn Terminal, question: &str) -> Result<bool, Ended> {
    loop {
        terminal.write(question);
        match line(terminal)?.to_ascii_lowercase().as_str() {
            "" | "y" | "yes" => return Ok(true),
            "n" | "no" => return Ok(false),
            _ => terminal.write("Answer y or n.\n"),
        }
    }
}

/// Asks where the preset goes, and writes it there; a file that is there is never changed.
fn place(terminal: &mut dyn Terminal, here: &Path, text: &str) -> Result<PathBuf, Ended> {
    loop {
        let default = preset::free_name(here);
        let shown = default.strip_prefix(here).unwrap_or(&default).display().to_string();
        terminal.write(&format!("Write the preset to [{shown}]: "));
        let answer = line(terminal)?;
        let path = match answer.as_str() {
            "" => default,
            given => here.join(given),
        };
        match preset::write_new(&path, text) {
            Ok(()) => return Ok(super::absolute(&path)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                terminal.write(&format!(
                    "{} is there, and ares setup never changes a file: name another.\n",
                    path.display()
                ));
            }
            Err(error) => terminal.write(&format!("Cannot write {}: {error}.\n", path.display())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recommend::Recommendation;

    /// Every model of the table is said to be what its tensors make it: a mixture where they hold
    /// experts, else dense. Muse Glimmer was called a mixture.
    #[test]
    fn each_model_of_the_table_is_said_to_be_what_it_is() {
        for named in ares_hub::table::models() {
            let tensors = named.tensors(&named.quants[0], false);
            let said = match tensors.iter().any(|tensor| tensor.name.contains("_exps.")) {
                true => "a mixture of experts in VRAM, RAM and on the drive",
                false => "dense, all of it in VRAM",
            };
            assert_eq!(kind(named), said, "{}", named.name);
        }
        let of = |name: &str| kind(ares_hub::table::named(name).unwrap());
        assert!(of("muse-glimmer").starts_with("dense"));
        assert!(of("qwen4-35b-a3b").starts_with("a mixture"));
    }

    /// The plan names every file that a load without `--drafters` fetches, since it ends with the
    /// word that nothing else is.
    #[test]
    fn the_plan_names_every_drafter_that_is_fetched() {
        let plan_of = |name: &str| {
            let named = ares_hub::table::named(name).unwrap();
            let quant = named.quant("UD-Q4_K_XL").unwrap();
            let survey = Survey {
                machine: Vec::new(),
                refused: None,
                dir: PathBuf::from("/models"),
                free: None,
                models: Vec::new(),
            };
            let offer = Offer {
                named,
                recommendation: Recommendation {
                    model: named.name,
                    title: named.title,
                    quant: Some(quant.name),
                    why: "the test".into(),
                    quants: Vec::new(),
                },
                here: vec![quant.name],
                begun: Vec::new(),
            };
            plan(&survey, &offer, quant)
        };
        for named in ares_hub::table::models() {
            let text = plan_of(named.name);
            assert!(text.contains("Nothing else is sent or fetched"), "{text}");
            assert!(!text.contains("no drafter"), "{text}");
            assert!(!text.contains("has no MTP block"), "{text}");
            if let Some(dflash) = &named.dflash {
                let size = Bytes(dflash.file.bytes);
                let file = format!("{} of {} ({size})", dflash.file.path, dflash.source.repository);
                assert!(text.contains(&file), "{text}");
            }
        }
        // Beside an MTP block it is the second drafter, and without one the only.
        assert!(plan_of("qwen3.8-27b").contains("  a second drafter: Qwen3.8-27B-DFlash2-Q8_0"));
        let text = plan_of("muse-glimmer");
        assert!(text.contains("  the drafter: "), "{text}");
        assert!(!text.contains("second drafter"), "{text}");
        // The 35B has no DFlash2 drafter that Ares fetches.
        assert!(!plan_of("qwen4-35b-a3b").contains("second drafter"));
    }
}
