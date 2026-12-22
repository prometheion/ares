//! The conversation used last keeps a checkpoint within a page of its prompt's
//! end while the cache has no more than the two places of its floor (#491):
//! the same text with another question at its end, a turn whose last reply comes
//! back otherwise, requests side by side, at every length of a prompt.

use std::sync::Arc;

use ares_api::LostState;
use ares_runtime::PinnedRam;

use super::*;

/// The prompt's spacing between checkpoints: eight pages, and a widest step of
/// four of them (Flash-Next: 8192 cells in passes of up to 32 768 rows).
const SPACING: u32 = 8 * PAGE;

/// A recurrent model whose prompts are read in wide steps that save inside
/// their rows (`inside`), or in steps cut at the checkpoints.
fn shape(inside: bool) -> impl Fn(&mut SyntheticConfig) + Copy {
    move |c| {
        c.max_rows = 4 * SPACING;
        c.own_rows = 16;
        c.inner_saves = inside;
        c.pauses_wide_steps = inside;
    }
}

/// An engine of `slots` slots whose tier of experts wants all the RAM there is
/// beside the cache's floor, and uses none of it: a place beyond the floor's can be
/// locked, as when the tier has just given pieces back.
fn floor(inside: bool, slots: u32) -> Rig {
    let ram = PinnedRam::new(4 << 20);
    ram.want_experts(1 << 40, 0);
    floor_with(inside, slots, ram, |host| host)
}

/// [`floor`] with the books `ram`, whose executor `adjust` shapes further.
fn floor_with(
    inside: bool,
    slots: u32,
    ram: PinnedRam,
    adjust: impl FnOnce(HostExecutor) -> HostExecutor,
) -> Rig {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 4096;
    config.prefix_cache = Some(CHECKPOINT);
    shape(inside)(&mut config);
    let model = Arc::new(SyntheticModel::new(config).unwrap());
    let config = RuntimeConfig {
        pages: 600,
        cells_per_page: PAGE,
        max_slots: slots,
        window_rows: 1,
        warm_up: false,
        cache_ram: 64 * CHECKPOINT,
        checkpoint_prompt_interval: SPACING,
        checkpoint_generation_interval: 2 * PAGE,
        ..RuntimeConfig::default()
    };
    engine_with(&model, config, move |host| adjust(host.with_ram(ram)))
}

/// Where the text parts after the anchor, less than a page is replayed; before
/// it (always for a model whose anchor is the prompt's end itself), no more than
/// the rows since the last checkpoint inside the prompt. Until #491 the rows replayed went from none over 432 to 896 to all 1888,
/// by the length of the prompt alone: the request's end state took the place
/// of its anchor, which lay closest after another checkpoint, and where the
/// other one lay in a place beyond the floor's the trim took that too.
#[test]
fn the_same_text_with_another_question_resumes_near_its_end_at_every_length() {
    for inside in [true, false] {
        for len in [40, 90, 130, 300, 700, 1100, 1300, 1537, 1554, 1700, 1900, 2100, 2300, 2700] {
            let e = floor(inside, 1);
            let text = text_of(36, len);
            e.ask(&format!("{text}{}", text_of(1, 12)), 10);
            let other = format!("{text}{}", text_of(2, 12));
            let got = e.ask(&other, 10);
            let (cached, replayed) = (got.report.cached_tokens, got.report.replayed_rows);
            assert!(cached + PAGE > len as u32, "inside {inside}, {len} tokens: {cached} found");
            let anchor = (len as u32 + 11) / PAGE * PAGE;
            let most = if inside && anchor <= len as u32 { PAGE } else { SPACING + PAGE };
            assert!(replayed <= most, "inside {inside}, {len} tokens: {replayed} replayed");
            assert_eq!(got.run.text, fresh_run(long(inside), &other, 10).text, "{len} tokens");
            e.consistent();
        }
    }
}

/// [`shape`] with the context of these tests, for an engine without a cache.
fn long(inside: bool) -> impl Fn(&mut SyntheticConfig) {
    move |c| {
        shape(inside)(c);
        c.context_length = 4096;
    }
}

/// A conversation of several turns whose last reply the client sends back in
/// other words (thinking dropped, a call's arguments completed), after replies
/// short and long enough for checkpoints of their own: each turn finds the text
/// up to the last prompt's end and replays less than a page of it.
#[test]
fn every_turn_after_a_reply_sent_back_otherwise_resumes_at_the_last_prompt_s_end() {
    for inside in [true, false] {
        for reply in [6, 100] {
            let e = floor(inside, 1);
            let mut text = text_of(36, 1900);
            e.ask(&text, reply);
            for turn in 0..5 {
                let before = text.chars().count() as u32;
                text = format!("{text}{}", text_of(50 + turn, 30 + 170 * turn as usize));
                let got = e.ask(&text, reply);
                let (cached, replayed) = (got.report.cached_tokens, got.report.replayed_rows);
                let case = format!("inside {inside}, replies of {reply}, turn {turn}");
                assert!(cached + PAGE >= before, "{case}: {cached} of {before} found");
                assert!(replayed <= PAGE, "{case}: {replayed} replayed");
                assert_eq!(got.run.text, fresh_run(long(inside), &text, reply).text, "{case}");
            }
            e.consistent();
        }
    }
}

/// The tier of experts takes the memory the cache had for more places while a
/// prompt is read (the K and V of a long one grow into the limit): whichever step
/// it is, the same text with another question resumes near its end.
#[test]
fn a_tier_that_takes_the_places_while_a_prompt_is_read_leaves_its_anchor() {
    for inside in [true, false] {
        for at in 1..20 {
            let ram = PinnedRam::new(4 << 20);
            let (books, steps) = (ram.clone(), AtomicU32::new(0));
            // Room for five places besides what the tier wants, and at step `at` none.
            ram.want_experts((4 << 20) - 5 * CHECKPOINT, 0);
            let e = floor_with(inside, 1, ram, move |host| {
                host.with_observer(move |_| {
                    if steps.fetch_add(1, Ordering::SeqCst) + 1 == at {
                        books.want_experts(1 << 40, 0);
                    }
                })
            });
            let text = text_of(36, 1892);
            e.ask(&format!("{text}{}", text_of(1, 12)), 10);
            let got = e.ask(&format!("{text}{}", text_of(2, 12)), 10);
            let (cached, replayed) = (got.report.cached_tokens, got.report.replayed_rows);
            assert!(cached + PAGE > 1892, "inside {inside}, step {at}: {cached} found");
            let most = if inside { PAGE } else { SPACING + PAGE };
            assert!(replayed <= most, "inside {inside}, step {at}: {replayed} replayed");
            e.consistent();
        }
    }
}

/// Two conversations that run side by side leave their two anchors in the
/// floor's two places, whichever ends last: either goes on from its own.
#[test]
fn conversations_side_by_side_keep_both_their_anchors() {
    for (inside, next) in [(true, 0), (true, 1), (false, 0), (false, 1)] {
        let e = floor(inside, 2);
        let texts: Vec<String> = (0..2).map(|i| text_of(60 + i, 900 + 250 * i as usize)).collect();
        let asks: Vec<Handle> = (texts.iter().enumerate())
            .map(|(i, text)| start(&e.rt, request(text, Some(10 + 20 * i as u32))).unwrap())
            .collect();
        asks.into_iter().for_each(|ask| drop(ask.finish()));
        let got = e.ask(&format!("{}{}", texts[next], text_of(7, 5)), 1);
        let case = format!("inside {inside}, conversation {next}: {:?}", got.report);
        assert!(got.report.cached_tokens + PAGE > 900 + 250 * next as u32, "{case}");
        assert!(got.report.replayed_rows <= PAGE, "{case}");
        e.consistent();
    }
}

/// A prompt whose checkpoints went for another conversation's runs all of its
/// cached rows again. It takes no more steps for that than the prompt read
/// anew, and its first progress says how many rows run again and why. Until
/// #491 replayed rows were cut at every checkpoint they passed: 99 328 of them
/// took 141 s on Flash-Next, where the prompt read anew took 123 s.
#[test]
fn a_replay_of_a_whole_prompt_takes_the_steps_of_reading_it_and_says_why() {
    let e = floor(true, 1);
    let text = text_of(36, 1900);
    let steps = |e: &Rig| e.snapshot().counters.steps;
    e.ask(&text, 1);
    let anew = steps(&e);
    for i in 0..2 {
        e.ask(&text_of(70 + i, 700), 10);
    }
    let before = steps(&e);
    let again = request(&text, Some(1));
    let id = again.id;
    let (_, progress) = start(&e.rt, again).unwrap().finish_with_progress();
    let report = *snapshot(&e.rt).request(id).expect("the request ended");
    assert!(report.replayed_rows > 1800, "{report:?}");
    let more = steps(&e) - before;
    assert!(more <= anew + 1, "{more} steps, {anew} for the prompt read anew");
    let first = progress.first().expect("a prompt says where it begins");
    let replay = first.replay.expect("rows run again");
    assert_eq!((replay.rows, replay.from, replay.places), (report.replayed_rows, 0, 2));
    assert_eq!(replay.why, LostState::NewerTaken);
    e.consistent();
}
