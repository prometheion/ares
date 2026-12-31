//! The conversation used last keeps a checkpoint within a page of its prompt's
//! end while the cache has no more than the places of its floor (#491):
//! the same text with another question at its end, a turn whose last reply comes
//! back otherwise, requests side by side, at every length of a prompt.

use std::sync::Arc;

use ares_api::{GenerateRequest, LostState};
use ares_runtime::{ExpertsWorth, FarPages, PinnedRam, SsdGate};

use super::*;

/// The prompt's spacing between checkpoints: eight pages, and a widest step of
/// four of them (Flash-Next: 8192 cells in passes of up to 32 768 rows).
const SPACING: u32 = 8 * PAGE;
/// The spacing of a reply's checkpoints.
const REPLY: u32 = 2 * PAGE;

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
    floor_over(inside, slots, None, ram, adjust)
}

/// [`floor_with`] over a level on SSD.
fn floor_over(
    inside: bool,
    slots: u32,
    ssd: Option<SsdConfig>,
    ram: PinnedRam,
    adjust: impl FnOnce(HostExecutor) -> HostExecutor,
) -> Rig {
    floor_of(inside, slots, ssd, |_| {}, ram, adjust)
}

/// [`floor_over`] with a model that `more` shapes further.
fn floor_of(
    inside: bool,
    slots: u32,
    ssd: Option<SsdConfig>,
    more: impl Fn(&mut SyntheticConfig),
    ram: PinnedRam,
    adjust: impl FnOnce(HostExecutor) -> HostExecutor,
) -> Rig {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 4096;
    config.prefix_cache = Some(CHECKPOINT);
    config.durable = ssd.is_some().then_some(1);
    shape(inside)(&mut config);
    more(&mut config);
    let model = Arc::new(SyntheticModel::new(config).unwrap());
    let config = RuntimeConfig {
        pages: 1200,
        cells_per_page: PAGE,
        max_slots: slots,
        window_rows: 1,
        warm_up: false,
        cache_ram: 64 * CHECKPOINT + ssd.as_ref().map_or(0, |_| FLOOR),
        checkpoint_prompt_interval: SPACING,
        checkpoint_generation_interval: REPLY,
        ssd,
        ..RuntimeConfig::default()
    };
    engine_with(&model, config, move |host| adjust(host.with_ram(ram)))
}

/// Where the text parts after the anchor, less than a page is replayed; before
/// it (always for a model whose anchor is the prompt's end itself), no more than
/// the rows since the last checkpoint a spacing before the prompt's end. Until #491 the rows replayed went from none over 432 to 896 to all 1888,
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
            // The state at the end takes the place of the one before the last rows where that
            // spares less than 16 times what it spares itself: a text of a few spacings.
            let end = 16 * (len as u32 + 22 - anchor);
            let most =
                if inside && anchor <= len as u32 { PAGE } else { (2 * SPACING + PAGE).max(end) };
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
/// up to the last prompt's end and replays no more of it than the turn before.
#[test]
fn every_turn_after_a_reply_sent_back_otherwise_finds_the_last_prompt_and_replays_a_turn() {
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
                // The state at the end of the reply may have taken the place of its prompt's
                // anchor: the rows of the last turn then, from where that one resumed.
                let turn_before = reply + 30 + 170 * (turn as u32).saturating_sub(1);
                assert!(replayed <= turn_before + SPACING, "{case}: {replayed} replayed");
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
            let most = if inside { PAGE } else { 2 * SPACING + PAGE };
            assert!(replayed <= most, "inside {inside}, step {at}: {replayed} replayed");
            e.consistent();
        }
    }
}

/// A prompt that shares only the first part of a long one, beside a tier of experts that wants all
/// the RAM there is: where a checkpoint inside the prompt spares more than the experts in its
/// bytes, there is a place for one beyond the floor's, and the rows since that one are replayed.
/// Until #483 the places of the floor went to the prompt's end, the reply's and the last message's
/// start, and all the rows that both prompts share were replayed.
#[test]
fn a_prompt_that_shares_a_part_of_a_long_one_resumes_inside_it() {
    for (inside, slots) in [(true, 1), (true, 2), (true, 4), (false, 1), (false, 2), (false, 4)] {
        // What a byte of the experts spares a step, in seconds.
        for (experts, stays) in [(1e-30, true), (1.0, false)] {
            for share in [900, 1100, 1300, 1500] {
                let ram = PinnedRam::new(4 << 20);
                ram.want_experts(1 << 40, 0);
                let slot = [(1u64 << 40, experts)].into();
                ram.set_experts_worth(Some(ExpertsWorth { slots: slot, drive: 0.0 }));
                let e = floor_with(inside, slots, ram, |host| host);
                let text = text_of(36, 1900);
                e.ask(&text, 10);
                let other = format!("{}{}", &text[..share], text_of(37, 400));
                let got = e.ask(&other, 10);
                let (cached, replayed) = (got.report.cached_tokens, got.report.replayed_rows);
                let case = format!("inside {inside}, {slots} slots, {share} shared, {experts}");
                assert!(cached + PAGE > share as u32, "{case}: {cached} found");
                if stays {
                    assert!(replayed <= share as u32 * 2 / 3, "{case}: {replayed} replayed");
                } else if slots == 1 {
                    // The experts are worth more: the floor is all there is.
                    assert!(replayed + PAGE > share as u32, "{case}: {replayed} replayed");
                }
                assert_eq!(got.run.text, fresh_run(long(inside), &other, 10).text, "{case}");
                // The place inside the prompt is not one of those its end needs.
                let again = e.ask(&format!("{text}{}", text_of(38, 12)), 10);
                let report = again.report;
                assert!(report.replayed_rows <= report.cached_tokens, "{case}: {report:?}");
                e.consistent();
            }
        }
    }
}

/// Where the room holds fewer checkpoints than a prompt passes, those inside it stay spread over
/// it: a prompt that shares any part of it replays about the rows between two of them. Until #483
/// the last ones stayed, and one that shared the first half replayed all of that half.
#[test]
fn the_few_places_inside_a_long_prompt_stay_spread_over_it() {
    for inside in [true, false] {
        for share in [700, 1000, 1500, 2000, 2600] {
            // Experts worth more than any place want all but the room of eight.
            let ram = PinnedRam::new(4 << 20);
            ram.want_experts((4 << 20) - 8 * CHECKPOINT, 0);
            let slots = [(1u64 << 40, 1.0)].into();
            ram.set_experts_worth(Some(ExpertsWorth { slots, drive: 0.0 }));
            let e = floor_with(inside, 1, ram, |host| host);
            let text = text_of(36, 3000);
            e.ask(&text, 10);
            let got = e.ask(&format!("{}{}", &text[..share], text_of(37, 400)), 10).report;
            let case = format!("inside {inside}, {share} shared: {got:?}");
            assert!(got.cached_tokens + PAGE > share as u32, "{case}");
            assert!(got.replayed_rows <= 600, "{case}");
            e.consistent();
        }
    }
}

/// Two conversations that run side by side leave their two anchors in the
/// floor's places, whichever ends last: either goes on from its own.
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
    for i in 0..8 {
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
    assert_eq!((replay.rows, replay.from, replay.places), (report.replayed_rows, 0, 3));
    assert_eq!(replay.why, LostState::NewerTaken);
    e.consistent();
}

/// Asks one request of `texts` each side by side, once all of them wait, with replies of
/// `reply` tokens; `hold` holds a step while it is set, and `held` says that one is held.
/// Each text goes on with its reply and `more` tokens, and the reports come back.
fn side_by_side(
    e: &Rig,
    texts: &mut [String],
    (hold, held): &(AtomicU32, AtomicU32),
    reply: u32,
    more: impl Fn(usize) -> String,
) -> Vec<RequestReport> {
    // A request that leaves the cache alone runs while the others come in.
    held.store(0, Ordering::SeqCst);
    hold.store(1, Ordering::SeqCst);
    let first = ares_api::GenerateRequest { cache: false, ..request("hold", Some(1)) };
    let first = start(&e.rt, first).unwrap();
    while held.load(Ordering::SeqCst) == 0 {
        std::thread::yield_now();
    }
    let asks: Vec<Handle> =
        texts.iter().map(|text| start(&e.rt, request(text, Some(reply))).unwrap()).collect();
    hold.store(0, Ordering::SeqCst);
    drop(first.finish());
    let ids: Vec<_> = asks.iter().map(|ask| ask.id).collect();
    let runs: Vec<Run> = asks.into_iter().map(Handle::finish).collect();
    for (i, run) in runs.iter().enumerate() {
        texts[i] = format!("{}{}{}", texts[i], run.text, more(i));
    }
    let s = snapshot(&e.rt);
    ids.iter().map(|id| *s.request(*id).expect("the request ended")).collect()
}

/// An executor that holds a step while the first number of `gate` is set.
fn gated(gate: &Arc<(AtomicU32, AtomicU32)>) -> impl FnOnce(HostExecutor) -> HostExecutor {
    let gate = gate.clone();
    move |host| {
        host.with_observer(move |_| {
            while gate.0.load(Ordering::SeqCst) == 1 {
                gate.1.store(1, Ordering::SeqCst);
                std::thread::yield_now();
            }
        })
    }
}

/// Agents that take turns and then ask side by side, over a level on SSD: two states
/// come back from the drive in one pump, and both prompts find theirs or one of them
/// goes on. In #491's first version the trim after the pump gave both up for the
/// remembered anchor of the third conversation, and the prompts read the drive again
/// for ever (review 1).
#[test]
fn states_that_come_back_from_the_drive_stay_for_the_prompts_that_wait_for_them() {
    for (inside, n) in [(false, 3), (true, 3), (false, 2), (true, 2)] {
        for _ in 0..3 {
            let dir = TempDir::new("landed");
            let ram = PinnedRam::new(4 << 20);
            ram.want_experts(1 << 40, 0);
            let gate = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
            let e = floor_over(inside, n + 1, Some(store(&dir.0)), ram, gated(&gate));
            let mut texts: Vec<String> =
                (0..n as usize).map(|i| text_of(200 + i as u64, 900 + 200 * i)).collect();
            for turn in 0..4 {
                for (i, text) in texts.iter_mut().enumerate() {
                    let got = e.ask(text, 20);
                    let more = text_of(1000 + turn * 10 + i as u64, 60);
                    *text = format!("{text}{}{more}", got.run.text);
                }
            }
            for turn in 0..4 {
                let more = |i| text_of(3000 + turn * 10 + i as u64, 60);
                for report in side_by_side(&e, &mut texts, &gate, 20, more) {
                    assert!(report.replayed_rows <= 4 * SPACING, "inside {inside}: {report:?}");
                }
            }
            e.consistent();
        }
    }
}

/// Two conversations asked side by side round after round, without a drive: each goes on
/// from its own anchor every time.
#[test]
fn conversations_asked_side_by_side_again_and_again_resume_from_their_own_anchors() {
    for inside in [true, false] {
        let ram = PinnedRam::new(4 << 20);
        ram.want_experts(1 << 40, 0);
        let gate = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
        let e = floor_with(inside, 3, ram, gated(&gate));
        let mut texts: Vec<String> =
            (0..2).map(|i| text_of(80 + i, 900 + 200 * i as usize)).collect();
        for round in 0..6 {
            let more = |i| text_of(4000 + round * 10 + i as u64, 60);
            for (i, report) in side_by_side(&e, &mut texts, &gate, 20, more).into_iter().enumerate()
            {
                // The reply of 20 tokens and what follows the anchor's page.
                let case = format!("inside {inside}, round {round}, {i}: {report:?}");
                assert!(report.replayed_rows <= 20 + PAGE, "{case}");
                let new = report.prompt_tokens - report.cached_tokens;
                assert!(round == 0 || new <= 60 + PAGE, "{case}");
            }
        }
        e.consistent();
    }
}

/// A request that waits for a slot keeps the checkpoint it is to resume from while another
/// conversation goes on: until review 1 of #491 the anchor of the one that ran took its
/// place, and the one that waited replayed its whole text.
#[test]
fn a_request_that_waits_keeps_the_checkpoint_it_is_to_resume_from() {
    for inside in [true, false] {
        let ram = PinnedRam::new(4 << 20);
        ram.want_experts(1 << 40, 0);
        let gate = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
        let e = floor_with(inside, 3, ram, gated(&gate));
        let mut texts: Vec<String> =
            (0..2).map(|i| text_of(80 + i, 900 + 200 * i as usize)).collect();
        side_by_side(&e, &mut texts, &gate, 20, |i| text_of(4000 + i as u64, 60));
        // Two requests that leave the cache alone hold two of the three slots.
        let others: Vec<Handle> = (0..2)
            .map(|_| ares_api::GenerateRequest { cache: false, ..request("hold", Some(3000)) })
            .map(|other| start(&e.rt, other).unwrap())
            .collect();
        others.iter().for_each(|other| drop(other.wait_for_text(1)));
        // Both are in line before the first of them starts.
        gate.1.store(0, Ordering::SeqCst);
        gate.0.store(1, Ordering::SeqCst);
        while gate.1.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let asks: Vec<Handle> =
            texts.iter().map(|text| start(&e.rt, request(text, Some(20))).unwrap()).collect();
        gate.0.store(0, Ordering::SeqCst);
        let ids: Vec<_> = asks.iter().map(|ask| ask.id).collect();
        asks.into_iter().for_each(|ask| drop(ask.finish()));
        let s = snapshot(&e.rt);
        for id in ids {
            let report = s.request(id).expect("the request ended");
            assert!(report.replayed_rows <= 20 + PAGE, "inside {inside}: {report:?}");
        }
        others.into_iter().for_each(|other| drop(other.finish()));
        e.consistent();
    }
}

/// The same text with another last message, after other conversations and in an empty
/// cache, with one slot and with several, as plain text and as a conversation whose
/// messages the prompt names: it resumes from the last checkpoint before the message, at
/// every length. In #491's first version the anchor of the conversation before took that
/// checkpoint's place, and one inside the last message did at 4 of 12 lengths (review 1).
#[test]
fn another_last_message_resumes_before_it_after_other_conversations_too() {
    use ares_api::Role;
    for (inside, slots) in [(true, 1), (true, 4), (false, 1), (false, 4)] {
        for (turns, named) in [(0, false), (1, true), (2, false), (2, true)] {
            for len in (0..12).map(|i| 1500 + 53 * i) {
                let e = floor(inside, slots);
                let mut other = text_of(500, 700);
                for turn in 0..turns {
                    e.ask(&other, 10);
                    other = format!("{other}{}", text_of(501 + turn, 200));
                }
                let text = text_of(36, len);
                let ask = |last: u64| match named {
                    false => e.ask(&format!("{text}{}", text_of(last, 60)), 10),
                    true => {
                        let messages = [
                            (Role::User, text.clone()),
                            (Role::Assistant, "Yes.".to_owned()),
                            (Role::User, text_of(last, 60)),
                        ];
                        e.ask_chat(&messages, 10)
                    }
                };
                ask(1);
                let report = ask(2).report;
                let case = format!("inside {inside}, {slots} slots, {turns} turns, {len}");
                assert!(report.cached_tokens + PAGE > len as u32, "{case}: {report:?}");
                let most = if named { SPACING + PAGE } else { 2 * SPACING };
                assert!(report.replayed_rows <= most, "{case}, named {named}: {report:?}");
                e.consistent();
            }
        }
    }
}

/// An agent's turns, each of which sends the reply back whole with a tool's result after
/// it: at most the spacing of a reply's checkpoints is replayed, however long the reply,
/// and the same prompt asked again still finds its anchor.
#[test]
fn a_long_reply_that_comes_back_whole_is_not_replayed_and_the_anchor_stays() {
    for inside in [true, false] {
        for reply in [20, 200, 600] {
            let e = floor(inside, 1);
            let mut text = text_of(36, 1000);
            for turn in 0..4 {
                let got = e.ask(&text, reply);
                let case = format!("inside {inside}, replies of {reply}, turn {turn}");
                assert!(got.report.replayed_rows <= REPLY, "{case}: {:?}", got.report);
                if turn == 3 {
                    let again = e.ask(&text, 1).report;
                    assert!(again.replayed_rows <= REPLY + PAGE, "{case}, again: {again:?}");
                    assert!(again.cached_tokens + PAGE >= again.prompt_tokens, "{case}: {again:?}");
                }
                text = format!("{text}{}{}", got.run.text, text_of(80 + turn, 40));
            }
            e.consistent();
        }
    }
}

/// Short questions on one long history, each with a long reply: the checkpoint they all
/// resume from lies within a page of their prompts' ends, so it is their anchor and stays
/// (#198), and the state at a reply's end takes the place of the one at the prompt's.
#[test]
fn short_questions_on_one_history_with_long_replies_all_resume_from_it() {
    for inside in [true, false] {
        let e = floor(inside, 1);
        let history = text_of(36, 1009);
        e.ask(&history, 10);
        for question in 0..4 {
            let text = format!("{history}{}", text_of(90 + question, 6));
            let got = e.ask(&text, 200);
            let case = format!("inside {inside}, question {question}: {:?}", got.report);
            assert!(got.report.replayed_rows <= PAGE, "{case}");
            assert!(got.report.cached_tokens >= 1008, "{case}");
        }
        e.consistent();
    }
}

/// A checkpoint that was due inside a wide step and found no place is what the log
/// names when a later prompt replays for it.
#[test]
fn a_replay_for_a_save_inside_a_step_that_found_no_place_says_so() {
    let e = floor(true, 1);
    let text = text_of(36, 500);
    e.ask(&text, 1);
    // The step had places for the anchor and one before it, not for the one between.
    let other = request(&format!("{}{}", &text[..450], text_of(3, 40)), Some(1));
    let (_, progress) = start(&e.rt, other).unwrap().finish_with_progress();
    let replay = progress.first().and_then(|first| first.replay).expect("rows run again");
    assert_eq!((replay.from, replay.why), (2 * SPACING, LostState::NoPlace), "{replay:?}");
    e.consistent();
}

/// What an agent sends beside its long conversation between two turns, a title, a summary,
/// two or three at once, does not cost the conversation its place: each turn replays no more
/// than its last reply, but for the first, which may replay the rows since the checkpoint
/// before the prompt's end. Until review 2 of #491 the anchors of requests that run or ran side by
/// side outranked a conversation of any length, and every turn replayed all of it.
#[test]
fn short_requests_between_the_turns_of_a_long_conversation_leave_it_its_place() {
    for (inside, slots, sides) in
        [(true, 1, 3), (true, 2, 2), (true, 4, 1), (true, 4, 3), (false, 2, 2), (false, 4, 3)]
    {
        // Also a model that saves inside every step, whose steps hold several prompts.
        for own_rows in [16, 0] {
            for room in [0, 3, 6] {
                for (len, reply) in [(40, 10), (150, 150), (400, 60)] {
                    // Three at once of a fifth of its length each are worth more than it, once.
                    if len * sides as usize > 800 {
                        continue;
                    }
                    let ram = PinnedRam::new(4 << 20);
                    ram.want_experts(
                        if room == 0 { 1 << 40 } else { (4 << 20) - room * CHECKPOINT },
                        0,
                    );
                    let gate = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
                    let every = |c: &mut SyntheticConfig| c.own_rows = own_rows;
                    let e = floor_of(inside, slots, None, every, ram, gated(&gate));
                    let mut text = text_of(36, 2000);
                    for turn in 0..5 {
                        let got = e.ask(&text, 20);
                        let case = format!(
                            "inside {inside}, own rows {own_rows}, {slots} slots, room {room}, \
                             {sides} of {len} and {reply}, turn {turn}: {:?}",
                            got.report
                        );
                        let most = if turn == 1 { 2 * SPACING } else { 20 + PAGE };
                        assert!(got.report.replayed_rows <= most, "{case}");
                        text = format!("{text}{}{}", got.run.text, text_of(80 + turn, 60));
                        let mut asks: Vec<String> =
                            (0..sides).map(|i| text_of(9000 + 10 * turn + i, len)).collect();
                        side_by_side(&e, &mut asks, &gate, reply, |_| String::new());
                    }
                    e.consistent();
                }
            }
        }
    }
}

/// A long conversation that never comes back gives its place up to a short one that goes on
/// with side requests of its own, after a few turns.
#[test]
fn a_long_conversation_that_never_comes_back_makes_way_for_a_short_one() {
    for inside in [true, false] {
        for (gone, goes_on, sides) in [(3000, 300, 1), (3000, 700, 2), (1500, 300, 1)] {
            let ram = PinnedRam::new(4 << 20);
            ram.want_experts(1 << 40, 0);
            let gate = Arc::new((AtomicU32::new(0), AtomicU32::new(0)));
            let e = floor_with(inside, 4, ram, gated(&gate));
            e.ask(&text_of(35, gone), 20);
            let mut text = text_of(36, goes_on);
            for turn in 0..9 {
                let got = e.ask(&text, 20);
                let case = format!("inside {inside}, {gone} and {goes_on}, turn {turn}");
                let most = if turn < 4 { u32::MAX } else { 20 + PAGE };
                assert!(got.report.replayed_rows <= most, "{case}: {:?}", got.report);
                text = format!("{text}{}{}", got.run.text, text_of(80 + turn, 20));
                let mut asks: Vec<String> =
                    (0..sides).map(|i| text_of(9000 + 10 * turn + i, 40)).collect();
                side_by_side(&e, &mut asks, &gate, 10, |_| String::new());
            }
            e.consistent();
        }
    }
}

/// An agent's turns whose replies come back whole with a longer result after each: most of
/// them replay nothing, as the state at the reply's end takes the place of the prompt's
/// anchor while the checkpoint the request resumed from stays. With the anchor kept instead,
/// each turn replayed its reply.
#[test]
fn an_agent_s_turns_with_results_longer_than_the_replies_replay_little() {
    for inside in [true, false] {
        for (reply, result) in [(60u64, 200), (150, 400)] {
            let (mut rows, mut turns) = (0, 0);
            for seed in 0..4 {
                let e = floor(inside, 1);
                let mut rng = Rng(seed + 9);
                let mut text = text_of(3000 + seed, 700 + 13 * seed as usize);
                for turn in 0..20 {
                    let say = (reply / 2 + rng.below(reply)) as u32;
                    if text.len() as u32 + say >= 4000 {
                        break;
                    }
                    let got = e.ask(&text, say);
                    rows += got.report.replayed_rows;
                    turns += 1;
                    let more =
                        text_of(7000 + 50 * seed + turn, (result / 2 + rng.below(result)) as usize);
                    text = format!("{text}{}{more}", got.run.text);
                }
                e.consistent();
            }
            let case = format!("inside {inside}, replies of {reply}, results of {result}");
            assert!(rows <= turns * 2 * PAGE, "{case}: {rows} rows in {turns} turns");
        }
    }
}

/// Requests that wait behind short ones that keep coming read their states from the drive a
/// bounded number of times. Until review 2 of #491 the short prompts' anchors pushed a waiting
/// one's state out, and it was read again after each start and end: 72 to 664 times during
/// 1500 short requests.
#[test]
fn a_request_that_waits_under_load_reads_the_drive_a_few_times() {
    for (inside, waiting) in [(true, 1), (true, 3), (false, 1), (false, 3)] {
        let dir = TempDir::new("waits");
        let ram = PinnedRam::new(4 << 20);
        ram.want_experts(1 << 40, 0);
        let e = floor_over(inside, 3, Some(store(&dir.0)), ram, |host| {
            host.with_row_cost(Duration::from_micros(100), Duration::from_micros(1))
        });
        let texts: Vec<String> = (0..waiting).map(|i| text_of(5 + i, 1200)).collect();
        let texts: Vec<String> = (texts.iter())
            .map(|text| format!("{text}{}{}", e.ask(text, 20).run.text, text_of(60, 40)))
            .collect();
        for i in 0..4 {
            e.ask(&text_of(700 + i, 700), 20);
        }
        let before = e.written().counters.ssd.imports;
        // Of a better priority, though not by enough to take a running one's place: of its own
        // priority only a bounded number go ahead of a request that waits.
        let better = |text: &str| GenerateRequest { priority: -1, ..request(text, Some(8)) };
        let mut short = (0..).map(|i| start(&e.rt, better(&text_of(5000 + i, 30))).unwrap());
        let mut line: std::collections::VecDeque<Handle> = short.by_ref().take(6).collect();
        let asks: Vec<Handle> =
            texts.iter().map(|text| start(&e.rt, request(text, Some(8))).unwrap()).collect();
        for _ in 0..200 {
            drop(line.pop_front().expect("others wait").finish());
            line.extend(short.next());
        }
        line.into_iter().for_each(|other| drop(other.finish()));
        asks.into_iter().for_each(|ask| drop(ask.finish()));
        let imports = e.snapshot().counters.ssd.imports - before;
        // Eight times at most for each (`ASKS` of the cache).
        assert!(imports <= 8 * waiting, "inside {inside}, {waiting} wait: {imports} reads");
        e.consistent();
    }
}

/// A model that keeps K and V in host memory, at the floor: a conversation of short turns, whose
/// ends lie in one page, keeps the checkpoint its last request resumed from, and the last
/// message changed resumes there. Until 2026-12-24 the trim kept the last turn's partly used
/// page of the conversation only: that of the turn before went with its checkpoint, and such a
/// prompt replayed all of its text (19 922 rows, 27 s on Flash-Next).
#[test]
fn the_tail_a_short_turn_resumed_from_stays_with_its_conversation_s_far_pages() {
    for inside in [true, false] {
        for (more, reply) in [(3, 2), (4, 3), (2, 4)] {
            let ram = PinnedRam::new(4 << 20);
            ram.want_experts(1 << 40, 0);
            let far = Some(FarPages { first: 4, page_bytes: 256 });
            let e = floor_of(inside, 4, None, |c| c.far_pages = far, ram, |host| host);
            let mut text = text_of(36, 1000);
            for turn in 0..6 {
                let got = e.ask(&text, reply);
                let case = format!("inside {inside}, {more} and {reply}, turn {turn}");
                assert!(got.report.replayed_rows <= 2 * PAGE, "{case}: {:?}", got.report);
                if turn > 1 {
                    let cut = text.chars().count() - more;
                    let last: String = text.chars().take(cut).collect();
                    let other = e.ask(&format!("{last}{}", text_of(900 + turn, more)), reply);
                    assert!(other.report.replayed_rows <= 2 * PAGE, "{case}: {:?}", other.report);
                }
                text = format!("{text}{}{}", got.run.text, text_of(80 + turn, more));
            }
            e.consistent();
        }
    }
}

/// A long conversation and a shorter one that take turns, then short requests at once between
/// the long one's turns, over a drive that is slower than the engine: the long one resumes near
/// its end each time. Until 2026-12-24 checkpoints whose pages waited for the drive held both
/// places of the floor, and each of its turns replayed all of its text.
#[test]
fn behind_a_slow_drive_a_conversation_keeps_a_place_beside_short_requests() {
    for (inside, page_bytes) in [(true, 256), (true, 64), (false, 256), (false, 64)] {
        let dir = TempDir::new("behind");
        let ram = PinnedRam::new(4 << 20);
        ram.want_experts(1 << 40, 0);
        let gate =
            |ms| Some(SsdGate(Arc::new(move || std::thread::sleep(Duration::from_millis(ms)))));
        let ssd = SsdConfig {
            before_write: gate(10),
            before_read: gate(5),
            patience: Duration::from_millis(250),
            ..store(&dir.0)
        };
        let far = Some(FarPages { first: 4, page_bytes });
        let e = floor_of(
            inside,
            4,
            Some(ssd),
            |c| c.far_pages = far,
            ram,
            |host| host.with_row_cost(Duration::from_micros(100), Duration::from_micros(20)),
        );
        let ask = |text: &mut String, reply: u32, k: u64| {
            let got = e.ask(text, reply);
            *text = format!("{text}{}{}", got.run.text, text_of(8000 + k, 20));
            got.report
        };
        let (mut long, mut short) = (text_of(70, 3000), text_of(71, 1400));
        for turn in 0..2 {
            ask(&mut long, 60, turn);
            ask(&mut short, 40, 10 + turn);
        }
        let mut replayed = 0;
        for turn in 0..4 {
            let asks: Vec<Handle> = [(80, 4), (120, 12)]
                .iter()
                .map(|(len, reply)| (text_of(9000 + 10 * turn + len, *len as usize), *reply))
                .map(|(text, reply)| start(&e.rt, request(&text, Some(reply))).unwrap())
                .collect();
            asks.into_iter().for_each(|ask| drop(ask.finish()));
            replayed += ask(&mut long, 10, 20 + turn).replayed_rows;
        }
        // One whole replay may be left where the drive and the engine race; four were there.
        assert!(
            replayed < 2 * 3000,
            "inside {inside}, {page_bytes}: {replayed} rows in four turns"
        );
        e.consistent();
    }
}
