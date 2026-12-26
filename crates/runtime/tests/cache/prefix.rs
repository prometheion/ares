//! The index on the devices: the pages, tails and checkpoints the conductor
//! shares, restores, replays and evicts, and what the per-request reports say
//! it computed.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ares_api::Engine;
use ares_runtime::testing::{Gate, HostExecutor};
use ares_runtime::{
    ExpertsWorth, FarPages, FarPrice, PinnedRam, RuntimeConfig, Split, StateCopyKind,
    SyntheticConfig, SyntheticModel,
};

use super::*;

fn model(
    prefix_cache: Option<u64>,
    configure: impl FnOnce(&mut SyntheticConfig),
) -> Arc<SyntheticModel> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 512;
    config.prefix_cache = prefix_cache;
    configure(&mut config);
    Arc::new(SyntheticModel::new(config).unwrap())
}

/// How a test shapes the synthetic model.
type Shape = fn(&mut SyntheticConfig);

/// A text that loops and changes its loop every 40 positions, so that drafts
/// are accepted and rejected both.
fn repeating(c: &mut SyntheticConfig) {
    c.context.window = 1;
    c.context.epoch = 40;
    c.context.buckets = 512;
    c.mtp_links = 7;
    c.mtp_accuracy = vec![0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4];
}

/// The rows of a window: drafts or none.
fn window(speculation: bool) -> u32 {
    if speculation { 8 } else { 1 }
}

/// A recurrent model whose checkpoints are taken at every page boundary of a
/// prompt and every two pages while generating.
fn config(pages: u32, checkpoints: u64) -> RuntimeConfig {
    RuntimeConfig {
        pages,
        cells_per_page: PAGE,
        max_slots: 16,
        window_rows: 1,
        warm_up: false,
        cache_ram: checkpoints * CHECKPOINT,
        checkpoint_prompt_interval: PAGE,
        checkpoint_generation_interval: 2 * PAGE,
        ..RuntimeConfig::default()
    }
}

/// Waits until the conductor has dispatched `n` steps, which an observer
/// counts in `steps`. It is inside the last of them, or about to be: what is
/// submitted from here on it takes in after that step.
fn dispatched(steps: &AtomicU32, n: u32) {
    let deadline = Instant::now() + LIMIT;
    while steps.load(Ordering::SeqCst) < n {
        assert!(Instant::now() < deadline, "the conductor never dispatched step {n}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// The first `n` tokens of a text: a token is a character here.
fn head(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

fn tokens_of(text: &str) -> u64 {
    text.chars().count() as u64
}

#[test]
fn the_same_prompt_twice_computes_only_what_the_cache_lacks_the_second_time() {
    let mut rng = Rng(7);
    let prompt = rng.prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    let first = e.ask(&prompt, 40);
    assert_eq!(first.run.usage.cached_prompt_tokens, 0);
    assert_eq!((first.report.cached_tokens, first.report.replayed_rows), (0, 0));
    assert_eq!(first.report.computed_rows, 100);

    let before = e.snapshot();
    let second = e.ask(&prompt, 40);
    assert_eq!(second.run.text, first.run.text, "the same tokens");
    assert_eq!(second.run.text, fresh(&prompt, 40), "and as with no cache at all");
    // 99 cells are looked up (the last token is always computed): 6 pages of
    // 16 and a tail of 3 with the state at its end, the checkpoint one cell
    // before the prompt's end: nothing is replayed and the last row runs.
    assert_eq!(second.run.usage.cached_prompt_tokens, 99);
    assert_eq!(second.run.usage.prompt_tokens, 100);
    assert_eq!(
        (second.report.cached_tokens, second.report.replayed_rows, second.report.computed_rows),
        (99, 0, 1)
    );
    let d = e.since(&before);
    assert_eq!(d["tokens"], 40);
    let c = e.snapshot().counters;
    assert_eq!((c.prefix_hits, c.cached_cells, c.checkpoints_restored), (1, 99, 1));
    e.consistent();
}

#[test]
fn a_request_without_the_cache_neither_starts_from_it_nor_leaves_anything_in_it() {
    let mut rng = Rng(11);
    let prompt = rng.prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    // llama.cpp's cache_prompt: false.
    let without = |e: &Rig| {
        let mut asked = request(&prompt, Some(40));
        asked.cache = false;
        let id = asked.id;
        let run = run_one(&e.rt, asked);
        (run, *snapshot(&e.rt).request(id).expect("the request ended"))
    };
    let (alone, report) = without(&e);
    assert_eq!((report.cached_tokens, report.computed_rows), (0, 100));
    let s = e.snapshot();
    assert_eq!((s.cached_pages, s.counters.checkpoints_saved), (0, 0), "it left nothing");
    assert_eq!(alone.text, fresh(&prompt, 40));
    // One that uses the cache finds nothing, and leaves the prompt there.
    let first = e.ask(&prompt, 40);
    assert_eq!(first.report.cached_tokens, 0);
    let s = e.snapshot();
    assert!(s.cached_pages > 0);
    // One without the cache computes the whole prompt again, and leaves the
    // cache as it found it.
    let (again, report) = without(&e);
    assert_eq!((report.cached_tokens, report.computed_rows), (0, 100));
    assert_eq!(again.text, alone.text);
    let after = e.snapshot();
    assert_eq!(after.cached_pages, s.cached_pages);
    assert_eq!(after.counters.checkpoints_saved, s.counters.checkpoints_saved);
    assert_eq!(after.counters.prefix_hits, 0);
    // The next one that uses it resumes at the prompt's end, as without the
    // other.
    let second = e.ask(&prompt, 40);
    assert_eq!((second.report.cached_tokens, second.report.computed_rows), (99, 1));
    e.consistent();
}

#[test]
fn without_checkpoints_a_hit_replays_every_cached_row_and_writes_none_of_them() {
    let mut rng = Rng(8);
    let prompt = rng.prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    // No budget: nothing to restore, so the 96 cached rows run again.
    let e = engine(&model, config(256, 0));
    let first = e.ask(&prompt, 20);
    let second = e.ask(&prompt, 20);
    assert_eq!(second.run.text, first.run.text);
    assert_eq!(second.run.text, fresh(&prompt, 20));
    assert_eq!(second.run.usage.cached_prompt_tokens, 96);
    assert_eq!(
        (second.report.cached_tokens, second.report.replayed_rows, second.report.computed_rows),
        (96, 96, 4)
    );
    let c = e.snapshot().counters;
    assert_eq!((c.checkpoints_saved, c.checkpoints_restored, c.replay_rows), (0, 0, 96));
    e.consistent();
}

#[test]
fn a_conversation_continued_turn_by_turn_resumes_at_the_tail_checkpoint() {
    let mut rng = Rng(11);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    let mut text = rng.prompt(70);
    let mut cells_left = 0u64;
    for turn in 0..5 {
        let before = e.snapshot();
        let answer = e.ask(&text, 30);
        assert_eq!(answer.run.text, fresh(&text, 30), "turn {turn}");
        let tokens = tokens_of(&text);
        if turn > 0 {
            // The last turn left the cells of its prompt and its answer but
            // the answer's last token, and the live state at their end: this
            // turn takes all of it and replays nothing.
            assert_eq!(u64::from(answer.run.usage.cached_prompt_tokens), cells_left, "turn {turn}");
            assert_eq!(answer.report.replayed_rows, 0, "turn {turn}");
            assert_eq!(u64::from(answer.report.computed_rows), tokens - cells_left, "turn {turn}");
            let d = e.since(&before);
            let copies = e.snapshot().counters.page_copies - before.counters.page_copies;
            // The tail is a partly used page that the turn copies before it
            // writes. A turn that resumes before its prompt's last page
            // boundary is cut at its anchor, one cell before its end, which
            // leaves a tail of its own that it copies too; one that resumes
            // past the boundary takes no cut for it.
            let page = u64::from(PAGE);
            let inside = |cells: u64| u64::from(!cells.is_multiple_of(page));
            let moved = (tokens - 1) / page * page > cells_left;
            let anchor = if moved { inside(tokens - 1) } else { 0 };
            assert_eq!(copies, inside(cells_left) + anchor, "turn {turn} {d:?}");
        }
        cells_left = tokens + 30 - 1;
        text = format!("{text}{}{}", answer.run.text, rng.prompt(12));
    }
    e.consistent();
}

/// Two conversations whose prompts begin with the same instructions, a little more than
/// a page, in the shape of the server's `real_reasoning_cache`: with room for the
/// checkpoints of both, the second goes on from the one at the end of that page, and no
/// turn replays a row.
#[test]
fn a_conversation_that_shares_only_its_first_page_resumes_at_the_checkpoint_there() {
    let page = 128;
    let model = model(Some(CHECKPOINT), |c| c.context_length = 8192);
    let settings = RuntimeConfig {
        cells_per_page: page,
        max_slots: 2,
        window_rows: 4,
        checkpoint_prompt_interval: page,
        checkpoint_generation_interval: page,
        ..config(64, 32)
    };
    let e = engine(&model, settings);
    let instructions = text_of(1, 180);
    for (conversation, prompt, reply) in [(0, 243, 772), (1, 1481, 600)] {
        let mut text = format!("{instructions}{}", text_of(2 + conversation, prompt - 180));
        for turn in 0..3 {
            let answer = e.ask(&text, reply);
            let case = format!("conversation {conversation}, turn {turn}: {:?}", answer.report);
            if turn == 0 {
                let shared = if conversation == 0 { 0 } else { page };
                assert_eq!(answer.report.cached_tokens, shared, "{case}");
            }
            assert_eq!(answer.report.replayed_rows, 0, "{case}");
            text = format!("{text}{}{}", answer.run.text, text_of(10 + turn, 70));
        }
    }
    assert_eq!(e.snapshot().counters.replay_rows, 0);
    e.consistent();
}

#[test]
fn a_prompt_that_diverges_inside_a_page_resumes_at_the_boundary_before_it() {
    let mut rng = Rng(12);
    let first = rng.prompt(100);
    // The same text up to 50, which is inside the fourth page, then another.
    let other = format!("{}{}", head(&first, 50), rng.prompt(40));
    for budget in [16, 0] {
        let model = model(Some(CHECKPOINT), |_| {});
        let e = engine(&model, config(256, budget));
        e.ask(&first, 30);
        let answer = e.ask(&other, 30);
        assert_eq!(answer.run.text, fresh(&other, 30), "budget {budget}");
        // Three whole pages are the same text. With checkpoints the one at
        // 48 is restored; without, the three pages are replayed.
        assert_eq!(answer.report.cached_tokens, 48, "budget {budget}");
        assert_eq!(answer.report.replayed_rows, if budget > 0 { 0 } else { 48 }, "budget {budget}");
        assert_eq!(answer.report.computed_rows, 90 - 48, "budget {budget}");
        e.consistent();
    }
}

#[test]
fn a_prompt_that_continues_into_the_middle_of_a_tail_takes_the_cells_it_shares() {
    let mut rng = Rng(13);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    // 40 tokens and 25 more: the cells end at 64 and the request leaves a
    // full page; 40 and 30 end at 69, a tail of 5 cells.
    let first = rng.prompt(40);
    let done = e.ask(&first, 30);
    // 69 cells: 4 pages and a tail of 5 cells. A prompt that follows the
    // answer for 3 of them and then goes its own way shares 4 pages and 3.
    let own = format!("{first}{}{}", head(&done.run.text, 64 - 40 + 3), rng.prompt(10));
    let answer = e.ask(&own, 20);
    assert_eq!(answer.run.text, fresh(&own, 20));
    assert_eq!(answer.report.cached_tokens, 67);
    // The tail's checkpoint is the state after 69 cells, not after 67: the
    // checkpoint at 64 is restored and 3 rows replayed.
    assert_eq!((answer.report.replayed_rows, answer.report.computed_rows), (3, 77 - 67));
    e.consistent();
}

#[test]
fn a_model_without_recurrent_state_shares_pages_and_tails_and_replays_nothing() {
    let mut rng = Rng(14);
    let prompt = rng.prompt(100);
    let model = model(Some(0), |_| {});
    let e = engine(&model, config(256, 0));
    let first = e.ask(&prompt, 40);
    let second = e.ask(&prompt, 40);
    assert_eq!(second.run.text, first.run.text);
    assert_eq!(second.run.text, fresh(&prompt, 40));
    assert_eq!(
        (second.report.cached_tokens, second.report.replayed_rows, second.report.computed_rows),
        (96, 0, 4)
    );
    // A conversation's next turn takes the tail as well.
    let next = format!("{prompt}{}more", first.run.text);
    let third = e.ask(&next, 10);
    assert_eq!(third.run.text, fresh(&next, 10));
    assert_eq!(third.report.cached_tokens, 100 + 40 - 1);
    assert_eq!(third.report.replayed_rows, 0);
    let c = e.snapshot().counters;
    assert_eq!((c.checkpoints_saved, c.checkpoints_restored, c.replay_rows), (0, 0, 0));
    e.consistent();
}

#[test]
fn a_model_that_does_not_take_part_has_no_cache() {
    let mut rng = Rng(15);
    let prompt = rng.prompt(100);
    let model = model(None, |_| {});
    let rt = Runtime::start(
        model.clone(),
        Box::new(HostExecutor::new(model.clone(), model.config().max_rows, 16)),
        config(256, 16),
    )
    .unwrap();
    let a = alone(&rt, &prompt, Some(20));
    let b = alone(&rt, &prompt, Some(20));
    assert_eq!(a, b);
    assert_eq!(b.usage.cached_prompt_tokens, 0);
    let s = snapshot(&rt);
    assert_eq!((s.cached_pages, s.pages_free), (0, s.pages_capacity), "nothing stays behind");
    assert_eq!(s.counters.prefix_hits + s.counters.replay_rows + s.counters.page_copies, 0);
}

#[test]
fn two_equal_prompts_submitted_together_share_from_the_first_full_page_and_one_is_held_back() {
    let mut rng = Rng(16);
    let prompt = rng.prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    let gate = Gate::new();
    let steps = Arc::new(AtomicU32::new(0));
    let e = engine_with(&model, config(256, 16), |host| {
        let steps = steps.clone();
        host.with_gate(gate.clone()).with_observer(move |_| {
            steps.fetch_add(1, Ordering::SeqCst);
        })
    });
    let expected = fresh_run(|_| {}, &prompt, 30);

    // Keep the conductor inside a step while both are submitted, so that it
    // takes them in one turn and starts them in one pass.
    gate.close();
    let busy = start(&e.rt, request("busy", Some(1))).unwrap();
    dispatched(&steps, 1);
    let (a, b) = (request(&prompt, Some(30)), request(&prompt, Some(30)));
    let (a_id, b_id) = (a.id, b.id);
    let (a, b) = (start(&e.rt, a).unwrap(), start(&e.rt, b).unwrap());
    gate.open();
    busy.finish();
    let (a, b) = (a.finish(), b.finish());
    assert_eq!(
        (a.text.as_str(), b.text.as_str()),
        (expected.text.as_str(), expected.text.as_str())
    );

    let s = e.snapshot();
    let (first, second) = (s.request(a_id).unwrap(), s.request(b_id).unwrap());
    // One of them was held back until the other had published the pages of
    // their prompt; it took all 6, the tail after them and the anchor's
    // checkpoint at its end, one cell before the prompt's end.
    assert_eq!(s.counters.requests_held, 1, "{s}");
    assert_eq!((first.cached_tokens, first.computed_rows), (0, 100));
    assert_eq!((second.cached_tokens, second.replayed_rows, second.computed_rows), (99, 0, 1));
    // The rows of the prompt that ran: "busy", the prompt, and its last row.
    assert_eq!(s.counters.prefill_rows, 4 + 100 + 1);
    e.consistent();
}

#[test]
fn a_prompt_that_arrives_while_another_computes_its_pages_waits_for_them() {
    let mut rng = Rng(17);
    let prompt = rng.prompt(300);
    let model = model(Some(CHECKPOINT), |_| {});
    let e =
        engine_with(&model, config(256, 32), |host| host.with_delay(Duration::from_micros(300)));
    let expected = fresh_run(|_| {}, &prompt, 20);
    let first = start(&e.rt, request(&prompt, Some(20))).unwrap();
    // The first prompt takes 19 steps of one page each.
    std::thread::sleep(Duration::from_millis(1));
    let later = request(&prompt, Some(20));
    let later_id = later.id;
    let later = start(&e.rt, later).unwrap();
    assert_eq!(first.finish().text, expected.text);
    assert_eq!(later.finish().text, expected.text);
    let s = e.snapshot();
    let report = s.request(later_id).unwrap();
    // Whenever it came, it computed no row of the pages that the first had
    // computed or was computing.
    assert!(report.cached_tokens >= 16, "{report:?}");
    assert_eq!(
        u64::from(report.computed_rows)
            + u64::from(report.replayed_rows)
            + u64::from(report.cached_tokens),
        300 + u64::from(report.replayed_rows)
    );
    assert!(s.counters.prefill_rows < 300 + 300 - 16 + 1, "{s}");
    e.consistent();
}

#[test]
fn a_request_held_for_a_page_that_is_given_up_computes_it_itself() {
    let mut rng = Rng(18);
    let prompt = rng.prompt(300);
    let model = model(Some(CHECKPOINT), |_| {});
    let gate = Gate::new();
    // The conductor stops in the second step, which is the first of the
    // request that computes the prompt. The gate is closed before the step is
    // counted, so whoever sees the count finds it closed.
    let (steps, stop) = (Arc::new(AtomicU32::new(0)), gate.clone());
    let e = engine_with(&model, config(256, 32), |host| {
        let steps = steps.clone();
        host.with_gate(gate.clone()).with_observer(move |_| {
            if steps.load(Ordering::SeqCst) == 1 {
                stop.close();
            }
            steps.fetch_add(1, Ordering::SeqCst);
        })
    });
    let expected = fresh_run(|_| {}, &prompt, 20);
    gate.close();
    // A prompt of one token takes one step (a longer one has its end apart).
    let busy = start(&e.rt, request("b", Some(1))).unwrap();
    // The conductor is inside the step of "b": the two prompts arrive
    // together, after it.
    dispatched(&steps, 1);
    let (owner, held) = (request(&prompt, Some(20)), request(&prompt, Some(20)));
    let (owner_id, held_id) = (owner.id, held.id);
    let (owner, held) = (start(&e.rt, owner).unwrap(), start(&e.rt, held).unwrap());
    gate.open();
    busy.finish();
    // The conductor is inside the second step, held at the gate: the first
    // request has read one page when it is cancelled, and the other has been
    // waiting for the second.
    dispatched(&steps, 2);
    e.rt.cancel(owner_id);
    gate.open();
    assert_eq!(owner.finish().finish, ares_api::FinishReason::Cancelled);
    assert_eq!(held.finish().text, expected.text);
    let s = e.snapshot();
    assert_eq!(s.counters.requests_held, 1);
    let report = s.request(held_id).unwrap();
    assert_eq!((report.cached_tokens, report.replayed_rows, report.computed_rows), (16, 0, 284));
    e.consistent();
}

#[test]
fn rejected_drafts_inside_a_tail_are_cut_and_the_next_turn_takes_exactly_what_was_accepted() {
    let mut rng = Rng(19);
    let model = model(Some(CHECKPOINT), repeating);
    let cfg = RuntimeConfig { window_rows: 8, ..config(512, 64) };
    let e = engine_with(&model, cfg, |host| host.with_delay(Duration::from_micros(100)));
    let mut ended_in_a_window = 0;
    for max_tokens in 20..70u32 {
        let len = 20 + rng.below(40) as usize;
        let first = rng.prompt(len);
        let before = e.snapshot();
        let said = e.ask(&first, max_tokens);
        assert_eq!(said.run.text, fresh_run(repeating, &first, max_tokens).text, "{max_tokens}");
        let d = e.since(&before);
        // The request ended with its last window: every cell but the last
        // token's, nothing of the drafts that were rejected.
        let cells = tokens_of(&first) + u64::from(max_tokens) - 1;
        ended_in_a_window += u64::from(d["accepted"] + d["rejected"] > 0);

        // The next turn continues the text and takes all those cells.
        let next = format!("{first}{}and on", said.run.text);
        let answer = e.ask(&next, 12);
        assert_eq!(answer.run.text, fresh_run(repeating, &next, 12).text, "{max_tokens}");
        assert_eq!(u64::from(answer.run.usage.cached_prompt_tokens), cells, "{max_tokens}");
        assert_eq!(answer.report.replayed_rows, 0, "{max_tokens}");
    }
    let c = e.snapshot().counters;
    assert!(c.drafts_accepted > 100 && c.drafts_rejected > 20, "{c:?}");
    assert!(ended_in_a_window > 10);

    // A stop string ends a request wherever it comes up, also in the middle
    // of the drafts that were accepted: what the request keeps ends there.
    for at in 8..50 {
        let len = 30 + rng.below(30) as usize;
        let first = rng.prompt(len);
        let long = fresh_run(repeating, &first, 80).text;
        let stop: String = long.chars().skip(at).take(2).collect();
        let mut stopped = request(&first, Some(80));
        stopped.stop = vec![stop.clone()];
        let said = run_one(&e.rt, stopped);
        assert_eq!(said.finish, ares_api::FinishReason::StopString(0), "{at}");
        let produced = u64::from(said.usage.completion_tokens);
        // The tokens of the stop string were generated and are cells too, but
        // the last token of the request has none.
        let cells = tokens_of(&first) + produced - 1;
        let written = head(&long, produced as usize);
        let next = format!("{first}{written}and on");
        let answer = e.ask(&next, 12);
        assert_eq!(answer.run.text, fresh_run(repeating, &next, 12).text, "{at}");
        assert_eq!(u64::from(answer.run.usage.cached_prompt_tokens), cells, "stop at {at}");
    }
    e.consistent();
}

#[test]
fn eviction_under_page_pressure_and_a_small_budget_of_ram_keeps_every_answer_equal() {
    let mut rng = Rng(21);
    let model = model(Some(CHECKPOINT), |c| c.context_length = 256);
    // 30 pages of 16 cells, and room for 3 checkpoints.
    let e = engine(&model, config(30, 3));
    // 12 prompts of 90 tokens and 20 more: 7 pages each, more than the pool.
    let prompts: Vec<String> = (0..12).map(|_| rng.prompt(90)).collect();
    let expected: Vec<Run> =
        prompts.iter().map(|p| fresh_run(|c| c.context_length = 256, p, 20)).collect();
    for round in 0..3 {
        for (i, prompt) in prompts.iter().enumerate() {
            let answer = e.ask(prompt, 20);
            assert_eq!(answer.run.text, expected[i].text, "round {round}, prompt {i}");
        }
    }
    // The prompt just asked is still there to be asked again.
    let again = e.ask(&prompts[11], 20);
    assert_eq!(again.run.text, expected[11].text);
    assert!(again.report.cached_tokens >= 80, "{:?}", again.report);

    let s = e.snapshot();
    let c = &s.counters;
    assert!(c.cache_pages_evicted > 20 && c.checkpoints_dropped > 5, "{s}");
    assert!(c.checkpoints_saved > 20 && c.checkpoints_restored > 0, "{s}");
    assert_eq!(s.pages_free + s.cached_pages, s.pages_capacity, "no page is lost");
    e.consistent();
}

#[test]
fn a_request_that_gives_way_goes_into_the_cache_and_comes_back_as_a_hit() {
    // 24 pages of 16 cells; a request of 26 prompt tokens and 180 of output
    // ends with 13 pages. The accounting is told to expect a twentieth of the
    // output, so it lets four in where two fit.
    for (name, speculation, shape) in [
        ("plain", false, (|_: &mut SyntheticConfig| {}) as Shape),
        ("repeating", true, repeating as Shape),
    ] {
        let shape_of = |c: &mut SyntheticConfig| {
            c.context_length = 256;
            shape(c);
        };
        let model = model(Some(CHECKPOINT), shape_of);
        let cfg = RuntimeConfig {
            output_ratio: 0.05,
            window_rows: window(speculation),
            ..config(24, 16)
        };
        let e = engine_with(&model, cfg, |host| host.with_delay(Duration::from_micros(100)));
        let jobs: Vec<String> = (0..4).map(|i| format!("writes more than expected {i}")).collect();
        let expected: Vec<Run> = jobs.iter().map(|p| fresh_run(shape_of, p, 180)).collect();
        // Requests that end at once teach the accounting to expect little.
        for i in 0..60 {
            let mut short = request(&format!("ends early {i}"), Some(200));
            short.stop = (0..=255u8).map(|b| ares_runtime::printable(b).to_string()).collect();
            run_one(&e.rt, short);
        }
        let before = e.snapshot();
        let handles: Vec<Handle> =
            jobs.iter().map(|p| start(&e.rt, request(p, Some(180))).unwrap()).collect();
        let ids: Vec<_> = handles.iter().map(|h| h.id).collect();
        for (i, handle) in handles.into_iter().enumerate() {
            let run = handle.finish();
            assert_eq!(run.text, expected[i].text, "{name}: request {i}");
            assert_eq!(run.usage.completion_tokens, 180);
        }
        let s = e.snapshot();
        let gave_way = s.counters.requests_suspended - before.counters.requests_suspended;
        assert!(gave_way >= 1, "{name}: the pool never ran short: {s}");
        // Each that gave way came back as a hit, not as a prompt of everything
        // it had written: it computed far fewer rows than it had, which
        // would be 26 + up to 180 for each time it came back.
        let hits = s.counters.prefix_hits - before.counters.prefix_hits;
        assert!(hits >= gave_way, "{name}: {hits} hits for {gave_way} that gave way");
        let computed: u32 = ids.iter().map(|id| s.request(*id).unwrap().computed_rows).sum();
        let rows_without_the_cache: u32 = ids.iter().map(|_| 26).sum::<u32>() + 180 * 4;
        assert!(
            computed < rows_without_the_cache / 2 + 4 * 26,
            "{name}: {computed} rows of the prompt and of what came back"
        );
        assert_eq!(s.pages_free + s.cached_pages, s.pages_capacity, "{name}");
        assert_eq!((s.active, s.waiting), (0, 0));
        e.consistent();
    }
}

#[test]
fn a_window_ends_where_a_checkpoint_is_due_whatever_it_drafts() {
    let mut rng = Rng(22);
    let model = model(Some(CHECKPOINT), repeating);
    for speculation in [false, true] {
        let e = engine_with(
            &model,
            RuntimeConfig { window_rows: window(speculation), ..config(256, 24) },
            |host| host.with_delay(Duration::from_micros(100)),
        );
        let prompt = rng.prompt(20);
        let before = e.snapshot();
        let said = e.ask(&prompt, 200);
        assert_eq!(said.run.text, fresh_run(repeating, &prompt, 200).text);
        let d = e.snapshot().counters;
        if speculation {
            assert!(d.drafts_accepted - before.counters.drafts_accepted > 50, "{d:?}");
        }
        // The anchor one cell before the prompt's end (19), in place of the
        // page boundary at 16, then every 32 cells from that boundary: 48, 80,
        // 112, 144, 176 and 208 (the cells end at 219), and the end of the
        // request.
        assert_eq!(
            d.checkpoints_saved - before.counters.checkpoints_saved,
            8,
            "speculation {speculation}: {d:?}"
        );
        e.consistent();
    }
}

/// What a record held, for the tests that look at what a device would be told.
#[derive(Clone, Debug)]
struct Seen {
    /// Slot, first position, rows, replay, direct.
    segments: Vec<(u32, u32, u32, bool, bool)>,
    states: Vec<(StateCopyKind, u32, u32)>,
    pages: Vec<(u32, u32, u32)>,
}

fn watched() -> (Arc<Mutex<Vec<Seen>>>, impl FnOnce(HostExecutor) -> HostExecutor) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    (seen, move |host: HostExecutor| {
        host.with_observer(move |record| {
            let segments = (0..record.segments())
                .map(|i| {
                    let s = record.segment(i);
                    (s.slot, s.pos0 as u32, s.n_rows, record.replay(i), s.direct)
                })
                .collect();
            let states = (0..record.state_copies())
                .map(|i| {
                    let c = record.state_copy(i);
                    (c.kind, c.slot, c.place)
                })
                .collect();
            let pages = (0..record.page_copies())
                .map(|i| {
                    let c = record.page_copy(i);
                    (c.from, c.to, c.cells)
                })
                .collect();
            log.lock().unwrap().push(Seen { segments, states, pages });
        })
    })
}

#[test]
fn a_prefill_step_ends_where_a_checkpoint_is_due_and_it_is_saved_with_the_next_record() {
    let mut rng = Rng(23);
    let prompt = rng.prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    let (seen, watch) = watched();
    let e = engine_with(&model, config(256, 16), watch);
    e.ask(&prompt, 5);
    let cold: Vec<Seen> = std::mem::take(&mut *seen.lock().unwrap());
    // One step per page: the prompt's rows end at every boundary, which is
    // where a checkpoint is due, and then at the prompt's anchor, one cell
    // before its end (it has no messages), in place of the last page
    // boundary, and at the end: no step more than with the anchor at 96.
    let ends: Vec<u32> = cold
        .iter()
        .flat_map(|r| r.segments.iter())
        .filter(|s| s.2 > 1 || s.1 < 100)
        .map(|s| s.1 + s.2)
        .collect();
    assert_eq!(ends, [16, 32, 48, 64, 80, 99, 100]);
    // A checkpoint taken at the commit of a step is saved with the next
    // record: the first record has none, each of the next 6 has one.
    let saves: Vec<usize> = cold
        .iter()
        .map(|r| r.states.iter().filter(|c| c.0 == StateCopyKind::Save).count())
        .collect();
    assert_eq!(saves[0], 0);
    assert!(saves[1..7].iter().all(|n| *n == 1), "{saves:?}");
    assert!(cold.iter().all(|r| r.segments.iter().all(|s| !s.3)), "nothing is replayed cold");
    let places: Vec<u32> = cold.iter().flat_map(|r| r.states.iter().map(|c| c.2)).collect();
    assert_eq!(places.len(), places.iter().collect::<std::collections::HashSet<_>>().len());

    // The same prompt again restores the checkpoint at its anchor, before its
    // first row: the first request left a tail of the 3 cells after page 6
    // with the state there (and one of 8 cells, of its end, beside it).
    // Nothing is replayed, and the last row runs.
    e.ask(&prompt, 5);
    let warm: Vec<Seen> = std::mem::take(&mut *seen.lock().unwrap());
    let first = &warm[0];
    let end = places[5];
    let restores: Vec<_> = first.states.iter().filter(|c| c.0 == StateCopyKind::Restore).collect();
    assert_eq!(restores.len(), 1);
    assert_eq!(restores[0].2, end, "the checkpoint taken at 99");
    assert_eq!((first.segments[0].1, first.segments[0].2, first.segments[0].3), (99, 1, false));
    // The records carry the saves (of the last request's end) before the
    // restores, as the device runs them.
    let kinds: Vec<StateCopyKind> = first.states.iter().map(|c| c.0).collect();
    assert!(
        kinds.windows(2).all(|w| w[0] == StateCopyKind::Save || w[1] == StateCopyKind::Restore)
    );
    e.consistent();
}

#[test]
fn rows_that_rebuild_state_are_marked_replay_and_the_copy_of_a_shared_page_is_in_the_record() {
    let mut rng = Rng(24);
    let model = model(Some(CHECKPOINT), |_| {});
    let (seen, watch) = watched();
    // No checkpoints: a hit replays from the start.
    let e = engine_with(&model, config(256, 0), watch);
    let first = rng.prompt(40);
    let said = e.ask(&first, 30);
    seen.lock().unwrap().clear();
    // 69 cells were left: 4 pages and a tail of 5 cells.
    let next = format!("{first}{}more", said.run.text);
    e.ask(&next, 5);
    let records = std::mem::take(&mut *seen.lock().unwrap());
    let replay: Vec<(u32, u32)> = records
        .iter()
        .flat_map(|r| r.segments.iter())
        .filter(|s| s.3)
        .map(|s| (s.1, s.1 + s.2))
        .collect();
    // 64 rows fit a step: 0..64, then 64..69.
    assert_eq!(replay, [(0, 64), (64, 69)]);
    assert!(records.iter().flat_map(|r| r.segments.iter()).filter(|s| s.3).all(|s| s.4), "direct");
    // The rows that write follow the last replayed one and start at 69.
    let writing: Vec<u32> =
        records.iter().flat_map(|r| r.segments.iter()).filter(|s| !s.3).map(|s| s.1).collect();
    assert_eq!(writing.first(), Some(&69));
    // The first write goes into a copy of the tail's page: 5 cells.
    let copies: Vec<(u32, u32, u32)> = records.iter().flat_map(|r| r.pages.clone()).collect();
    assert_eq!(copies.len(), 1, "{copies:?}");
    assert_eq!(copies[0].2, 5);
    assert_ne!(copies[0].0, copies[0].1);
    e.consistent();
}

/// A request and what an engine with no cache says to it.
struct Job {
    prompt: String,
    max_tokens: u32,
    expected: Run,
}

/// Requests that start with each other's text: slices of a few documents with
/// edits, conversations that go on with the answers, the same prompt again,
/// and prompts of their own. What each says is taken from an engine that has
/// no cache, one request at a time.
fn jobs(shape: Shape, rng: &mut Rng, n: usize, longest: u64) -> Vec<Job> {
    let model = model(None, shape);
    let reference = Runtime::start(
        model.clone(),
        Box::new(HostExecutor::new(model.clone(), model.config().max_rows, 16)),
        RuntimeConfig { window_rows: 1, warm_up: false, ..config(4096, 0) },
    )
    .unwrap();
    let documents: Vec<String> = (0..4)
        .map(|_| {
            let len = 150 + rng.below(70) as usize;
            rng.prompt(len)
        })
        .collect();
    let mut jobs: Vec<Job> = Vec::new();
    while jobs.len() < n {
        let kind = rng.below(5);
        let prompt = match kind {
            0 => {
                let len = 20 + rng.below(100) as usize;
                rng.prompt(len)
            }
            1 | 2 => {
                // A slice of a document, edited in a few places, and more.
                let mut chars: Vec<char> = documents[rng.below(4) as usize].chars().collect();
                chars.truncate(10 + rng.below(chars.len() as u64 - 10) as usize);
                if kind == 2 {
                    for _ in 0..1 + rng.below(3) {
                        let at = rng.below(chars.len() as u64) as usize;
                        chars[at] = char::from(b' ' + rng.below(95) as u8);
                    }
                }
                let more = rng.below(20) as usize;
                format!("{}{}", chars.into_iter().collect::<String>(), rng.prompt(more))
            }
            3 if !jobs.is_empty() => {
                // The conversation goes on after an answer.
                let last = &jobs[rng.below(jobs.len() as u64) as usize];
                let more = 5 + rng.below(15) as usize;
                format!("{}{}{}", last.prompt, last.expected.text, rng.prompt(more))
            }
            _ if !jobs.is_empty() => jobs[rng.below(jobs.len() as u64) as usize].prompt.clone(),
            _ => rng.prompt(40),
        };
        if prompt.chars().count() > 300 {
            continue;
        }
        let max_tokens = 1 + rng.below(longest) as u32;
        let expected = alone(&reference, &prompt, Some(max_tokens));
        jobs.push(Job { prompt, max_tokens, expected });
    }
    jobs
}

#[test]
fn many_requests_with_shared_prefixes_edits_and_tight_memory_all_say_what_they_say_alone() {
    // Each of the configurations runs the same requests twice, in parallel,
    // arriving at random times or all at once: the second time nearly
    // everything is cached.
    let shapes: [(&str, Shape); 2] = [("plain", |_| {}), ("repeating", repeating)];
    let mut gave_way = 0;
    for (shape_name, shape) in shapes {
        // A seed with which requests give way in the long runs, every time
        // (chosen again with the checkpoints at the prompts' ends, whose
        // tails give the accounting cached pages to give up first).
        let mut rng = Rng(3);
        let short = jobs(shape, &mut rng, 48, 60);
        let long = jobs(shape, &mut rng, 24, 150);
        // Name, pages, checkpoint places, slots, the output the accounting
        // expects, whether the requests arrive all at once (the conductor is
        // held in a step while they are sent, so it takes them in one turn),
        // and the requests.
        for (name, pages, checkpoints, slots, ratio, burst, jobs) in [
            ("roomy", 1024, 64, 16, 0.7, false, &short),
            ("tight, 3 checkpoints", 64, 3, 6, 0.1, false, &short),
            ("tight, no checkpoints", 48, 0, 4, 0.1, false, &short),
            ("tight, 2 checkpoints", 64, 2, 8, 0.1, false, &short),
            // Prompts are read in pieces at full speed, so fewer are half read
            // at once than when they trickled in: it takes more slots than
            // the pool can feed for requests to give way.
            ("long answers, 2 checkpoints", 36, 2, 16, 0.02, true, &long),
            ("long answers, 5 checkpoints", 36, 5, 16, 0.02, true, &long),
        ] {
            let model = model(Some(CHECKPOINT), shape);
            let cfg = RuntimeConfig {
                window_rows: 8,
                max_slots: slots,
                output_ratio: ratio,
                ..config(pages, checkpoints)
            };
            let gate = Gate::new();
            let steps = Arc::new(AtomicU32::new(0));
            let e = engine_with(&model, cfg, |host| {
                let steps = steps.clone();
                host.with_delay(Duration::from_micros(80)).with_gate(gate.clone()).with_observer(
                    move |_| {
                        steps.fetch_add(1, Ordering::SeqCst);
                    },
                )
            });
            for round in 0..2 {
                let mut arrival = Rng(77 + round);
                let busy = burst.then(|| {
                    // Nothing runs, so the next step is the one of "busy", and
                    // the conductor is inside it when the requests are sent.
                    let idle = steps.load(Ordering::SeqCst);
                    gate.close();
                    let busy = start(&e.rt, request("busy", Some(1))).unwrap();
                    dispatched(&steps, idle + 1);
                    busy
                });
                let handles: Vec<Handle> = jobs
                    .iter()
                    .map(|job| {
                        if !burst {
                            std::thread::sleep(Duration::from_micros(arrival.below(300)));
                        }
                        start(&e.rt, request(&job.prompt, Some(job.max_tokens))).unwrap()
                    })
                    .collect();
                gate.open();
                busy.map(Handle::finish);
                for (i, handle) in handles.into_iter().enumerate() {
                    let run = handle.finish();
                    let want = &jobs[i].expected;
                    let label = format!("{shape_name}, {name}, round {round}, request {i}");
                    assert_eq!(run.text, want.text, "{label}");
                    assert_eq!(run.finish, want.finish, "{label}");
                    assert_eq!(
                        run.usage.completion_tokens, want.usage.completion_tokens,
                        "{label}"
                    );
                    assert_eq!(run.usage.prompt_tokens, want.usage.prompt_tokens, "{label}");
                }
            }
            let s = e.snapshot();
            assert_eq!((s.active, s.waiting), (0, 0));
            assert_eq!(s.pages_free + s.cached_pages, s.pages_capacity, "{shape_name}, {name}");
            assert!(s.counters.prefix_hits >= 10, "{shape_name}, {name}: {s}");
            if pages <= 64 {
                assert!(s.counters.cache_pages_evicted > 0, "{shape_name}, {name}: {s}");
            }
            gave_way += u32::from(s.counters.requests_suspended > 0);
            e.consistent();
        }
    }
    assert!(gave_way >= 3, "requests gave way in {gave_way} of the runs");
}

#[test]
fn the_scenarios_of_an_engine_without_a_cache_run_clean_under_the_oracle() {
    // The oracle checks pages, tables and cut drafts of the ordinary path as
    // well: a model without a cache is a model without recurrent state to it.
    for speculation in [false, true] {
        let model = model(None, repeating);
        let cfg =
            RuntimeConfig { window_rows: window(speculation), max_slots: 64, ..config(4096, 0) };
        let e = engine_with(&model, cfg, |host| host.with_delay(Duration::from_micros(300)));
        output_is_independent_of_the_batch(&e.rt, Duration::from_micros(400));
        e.consistent();
    }
    let small = model(None, |c| c.context_length = 256);
    let cfg = RuntimeConfig { window_rows: 8, max_slots: 64, ..config(4096, 0) };
    let e = engine_with(&small, cfg, |host| host.with_delay(Duration::from_micros(500)));
    cancel_frees_pages_and_spares_the_others(&e.rt);
    e.consistent();

    let looping = model(None, |c| {
        c.context_length = 256;
        repeating(c);
    });
    let cfg = RuntimeConfig { output_ratio: 0.05, window_rows: 8, ..config(24, 0) };
    let e = engine_with(&looping, cfg, |host| host.with_delay(Duration::from_micros(100)));
    a_request_that_gives_way_comes_back_and_says_the_same(&e.rt);
    e.consistent();
}

/// The pages the records name as freed, and the pages their updates table, as
/// a device that keeps something per page would see them.
#[derive(Default)]
struct Pages {
    freed: Vec<u32>,
    tabled: std::collections::HashSet<u32>,
    /// The pages tabled after the first batch of requests.
    later: std::collections::HashSet<u32>,
    after_first: bool,
}

#[test]
fn every_page_a_request_used_is_named_as_freed_once_it_ended() {
    let mut rng = Rng(77);
    // No prefix cache: a request's pages are free when it ends.
    let model = model(None, |_| {});
    let seen = Arc::new(Mutex::new(Pages::default()));
    let log = seen.clone();
    let e = engine_with(&model, config(256, 0), move |host| {
        host.with_observer(move |record| {
            let mut pages = log.lock().unwrap();
            for (_, entries) in record.table_updates() {
                for page in entries.map(|k| record.entry(k)) {
                    pages.tabled.insert(page);
                    if pages.after_first {
                        pages.later.insert(page);
                    }
                }
            }
            for i in 0..record.freed() {
                let page = record.freed_page(i);
                pages.freed.push(page);
            }
        })
    });
    let mut first_batch = std::collections::HashSet::new();
    for n in 0..6 {
        let prompt = rng.prompt(20 + 25 * n);
        e.ask(&prompt, 12);
        if n == 4 {
            let mut pages = seen.lock().unwrap();
            first_batch = pages.tabled.clone();
            pages.after_first = true;
        }
    }
    // One more request, so that a record follows the last of the others.
    e.ask("again", 2);
    let pages = seen.lock().unwrap();
    assert!(!pages.freed.is_empty());
    // The pool hands out its lowest free page first, so a later request may hold a page
    // again before a record names it as freed: whatever a device kept for it is then the new
    // holder's.
    for page in &first_batch {
        assert!(
            pages.freed.contains(page) || pages.later.contains(page),
            "page {page} was used, never named as freed and never used again"
        );
    }
    assert!(pages.freed.iter().all(|p| pages.tabled.contains(p)), "only pages that were used");
    e.consistent();
}

/// A conversation as a request: the synthetic model writes each message as
/// `role: text` and a line break, and the reply after `assistant: `. The
/// parts of a conversation end where the text of a message starts and ends;
/// the system prompt's and the first message's are the roots.
pub(super) fn chat(
    messages: &[(ares_api::Role, String)],
    max_tokens: u32,
) -> ares_api::GenerateRequest {
    let mut request = request("", Some(max_tokens));
    request.prompt = ares_api::Prompt::Chat {
        messages: messages
            .iter()
            .map(|(role, text)| ares_api::Message::new(*role, text.as_str()))
            .collect(),
        tools: Vec::new(),
        variables: Vec::new(),
        continue_final: false,
    };
    request
}

/// The text the synthetic model renders a conversation as, for a request of
/// plain text that has the same tokens and no boundaries.
pub(super) fn rendered(messages: &[(ares_api::Role, String)]) -> String {
    let mut text: String =
        messages.iter().map(|(role, content)| format!("{}: {content}\n", role.as_str())).collect();
    text.push_str("assistant: ");
    text
}

impl Rig {
    pub(super) fn ask_chat(
        &self,
        messages: &[(ares_api::Role, String)],
        max_tokens: u32,
    ) -> Answer {
        let request = chat(messages, max_tokens);
        let id = request.id;
        let run = run_one(&self.rt, request);
        let report = *snapshot(&self.rt).request(id).expect("the request ended");
        Answer { run, report }
    }
}

/// Checkpoints at message boundaries only: no fixed distance in a prompt or
/// while generating, a boundary one page past the last checkpoint gets one.
fn boundary_config() -> RuntimeConfig {
    RuntimeConfig {
        checkpoint_prompt_interval: 4096,
        checkpoint_generation_interval: 4096,
        checkpoint_boundary_interval: PAGE,
        ..config(256, 64)
    }
}

#[test]
fn a_new_conversation_with_the_same_system_prompt_starts_from_its_root() {
    use ares_api::Role::{System, User};
    let mut rng = Rng(31);
    let system = rng.prompt(100);
    let first = [(System, system.clone()), (User, rng.prompt(30))];
    let second = [(System, system.clone()), (User, rng.prompt(30))];
    let model = model(Some(CHECKPOINT), |_| {});
    // The system message is `system: ` and 100 characters: it ends at 108,
    // and the first message's text starts at 115 after `\nuser: `. The roots
    // are the page boundaries at 96 and 112.
    let e = engine(&model, boundary_config());
    let a = e.ask_chat(&first, 20);
    assert_eq!(a.report.replayed_rows, 0);
    let b = e.ask_chat(&second, 20);
    assert_eq!(b.run.text, fresh(&rendered(&second), 20));
    assert_eq!((b.report.cached_tokens, b.report.replayed_rows), (112, 0));
    e.consistent();
    // The same texts without boundaries (plain text of the same tokens):
    // nothing is kept at the system prompt's end, every shared row runs again.
    let e = engine(&model, boundary_config());
    e.ask(&rendered(&first), 20);
    let b = e.ask(&rendered(&second), 20);
    assert_eq!((b.report.cached_tokens, b.report.replayed_rows), (112, 112));
    e.consistent();
}

#[test]
fn an_edited_message_replays_only_the_rows_from_the_boundary_before_it() {
    use ares_api::Role::{Assistant, System, User};
    let mut rng = Rng(32);
    let model = model(Some(CHECKPOINT), |_| {});
    // A conversation of five turns that comes whole (a client that sends a
    // history, a conversation the cache had lost), then again with its
    // second answer changed.
    let mut messages = vec![(System, rng.prompt(40))];
    for turn in 0..5 {
        messages.push((User, rng.prompt(25)));
        if turn < 4 {
            messages.push((Assistant, rng.prompt(30)));
        }
    }
    let mut edited = messages.clone();
    edited[4].1 = rng.prompt(30);
    // The text of the changed answer starts here.
    let shared = (rendered(&messages[..4]).len() as u32) / PAGE * PAGE;

    let e = engine(&model, boundary_config());
    let first = e.ask_chat(&messages, 20);
    assert_eq!(first.run.text, fresh(&rendered(&messages), 20));
    let answer = e.ask_chat(&edited, 20);
    assert_eq!(answer.run.text, fresh(&rendered(&edited), 20));
    // It takes the pages before the change and replays from a checkpoint
    // less than a piece of prompt (64 rows) before it.
    assert_eq!(answer.report.cached_tokens, shared);
    assert!(answer.report.replayed_rows < 64, "{:?}", answer.report);
    e.consistent();

    // Without boundaries (the same tokens as plain text) the history has a
    // checkpoint only at its end: the change replays every shared row.
    let e = engine(&model, boundary_config());
    e.ask(&rendered(&messages), 20);
    let answer = e.ask(&rendered(&edited), 20);
    assert_eq!((answer.report.cached_tokens, answer.report.replayed_rows), (shared, shared));
    e.consistent();
}

#[test]
fn the_same_prompt_asked_again_resumes_at_its_anchor_while_the_roots_keep_their_places() {
    use ares_api::Role::{Assistant, System, Tool, User};
    // The agent suite of the Strata comparison: a system prompt, a task, a
    // tool call and a long result, asked twice, then a question about the
    // answer. The roots of the system prompt (the page boundaries at 64 and
    // 80) keep their places; the conversation has the place left over, which
    // once held the end state of the first ask instead of its anchor, so the
    // second ask replayed every row after the roots.
    for places in [2, 3] {
        let mut rng = Rng(77);
        let long = |c: &mut SyntheticConfig| c.context_length = 4096;
        let model = model(Some(CHECKPOINT), long);
        let config = RuntimeConfig {
            checkpoint_prompt_interval: 1024,
            checkpoint_generation_interval: 256,
            checkpoint_boundary_interval: 128,
            ..config(1024, places)
        };
        let e = engine(&model, config);
        let mut messages = vec![(System, rng.prompt(70)), (User, rng.prompt(20))];
        let first = e.ask_chat(&messages, 12);
        messages.push((Assistant, first.run.text.clone()));
        messages.push((Tool, rng.prompt(600)));
        let once = e.ask_chat(&messages, 12);
        let again = e.ask_chat(&messages, 12);
        assert_eq!(again.run.text, once.run.text, "{places} places");
        assert_eq!(again.run.text, fresh_run(long, &rendered(&messages), 12).text);
        // 747 cells are looked up: 46 pages of 16 and 11 more. The tool
        // result ends before the last page boundary (the template's tokens for
        // the reply follow it), so the anchor is that boundary, and the
        // second ask restores its state there and replays nothing.
        let report = &again.report;
        assert_eq!((report.cached_tokens, report.replayed_rows), (736, 0), "{places} places");
        // The next turn continues the second ask's reply from its end state.
        messages.push((Assistant, again.run.text.clone()));
        messages.push((User, rng.prompt(20)));
        let next = e.ask_chat(&messages, 12);
        assert_eq!(next.run.text, fresh_run(long, &rendered(&messages), 12).text);
        assert_eq!(next.report.replayed_rows, 0, "{places} places: {:?}", next.report);
        e.consistent();
    }
}

/// The runtime's settings for the tests of paused steps: checkpoints of a prompt far apart,
/// so that a prompt read alone takes steps wider than the pieces of one read beside others.
fn paused_config() -> RuntimeConfig {
    RuntimeConfig { checkpoint_prompt_interval: 4 * PAGE * 4, ..config(256, 16) }
}

/// A model that reads a prompt alone in pieces may pause the step between two of them
/// (a long prompt read layer by layer, `StepOutput::paused`): the conductor runs the same
/// rows again, alone, until they are done; the answer and the cache are as without pauses.
#[test]
fn a_paused_step_runs_again_until_its_rows_are_done() {
    let mut rng = Rng(11);
    let prompt = rng.prompt(200);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let e = engine_with(&model, paused_config(), |host| host.with_pauses(16, 4));
    let first = e.ask(&prompt, 40);
    assert_eq!(first.run.text, fresh_run(shape, &prompt, 40).text, "as without pauses");
    let paused = e.snapshot().counters.steps_paused;
    assert!(paused >= 3, "{paused} steps paused");
    let second = e.ask(&prompt, 40);
    assert_eq!(second.run.text, first.run.text, "from the cache, as the first time");
    e.consistent();
}

/// The steps that measure what a step costs, at the start, run to their end where the model
/// pauses them, and the first request answers as without them (#357: a probe of 16 rows of the
/// 35B that read K and V beyond VRAM was a pass the model paused after its first piece, and the
/// first request's prompt found it paused in its slot and ended with 500).
#[test]
fn the_steps_that_measure_run_to_their_end_where_the_model_pauses_them() {
    let mut rng = Rng(15);
    let prompt = rng.prompt(200);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 64;
    let model = model(Some(CHECKPOINT), shape);
    let config = RuntimeConfig { warm_up: true, warm_up_prices: true, ..paused_config() };
    let e = engine_with(&model, config, |host| host.with_pauses(16, 4));
    let first = e.ask(&prompt, 20);
    assert_eq!(first.run.text, fresh_run(shape, &prompt, 20).text, "as without pauses");
    e.consistent();
}

/// The steps an executor ran: per step, the slot and the rows of each of its segments.
type Steps = Vec<Vec<(u32, u32)>>;

/// A request that comes while a step of another prompt is paused runs before that step
/// is done: the paused step waits for its turn, the new request's prompt is read in pieces
/// of its own, and both answer as they do alone.
#[test]
fn a_request_runs_between_the_pieces_of_a_paused_step() {
    let mut rng = Rng(12);
    let long = rng.prompt(240);
    let short = rng.prompt(10);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let pieces = 40;
    // A floor of generation that the rounds cannot reach: the short request gets half of
    // the time, a round for each piece of the long prompt.
    let config = RuntimeConfig { generation_floor: 1e6, ..paused_config() };
    // The first piece of the long prompt is held until the short request has been asked,
    // so that it comes while the step is paused however busy the machine is; and the steps
    // are counted as the executor runs them, not when the test thread gets to look.
    let gate = Gate::new();
    let (held, first_piece) = std::sync::mpsc::channel();
    let seen: Arc<Mutex<Steps>> = Arc::default();
    let observed = seen.clone();
    let closer = gate.clone();
    let e = engine_with(&model, config, |host| {
        host.with_pauses(16, pieces)
            .with_delay(Duration::from_millis(2))
            .with_gate(gate.clone())
            .with_observer(move |view| {
                let segments: Vec<(u32, u32)> = (0..view.segments())
                    .map(|i| view.segment(i))
                    .map(|s| (s.slot, s.n_rows))
                    .collect();
                let mut steps = observed.lock().unwrap();
                if steps.is_empty() {
                    closer.close();
                    let _ = held.send(());
                }
                steps.push(segments);
            })
    });
    let long_run = start(&e.rt, request(&long, Some(20))).unwrap();
    first_piece.recv_timeout(LIMIT).expect("the long prompt never ran");
    let short_run = start(&e.rt, request(&short, Some(5))).unwrap();
    gate.open();
    let short_done = short_run.finish();
    let long_done = long_run.finish();
    // A step of the long prompt runs in `pieces` pieces; the short request ran between
    // them, a round of its own for a piece of the long one.
    let steps = seen.lock().unwrap().clone();
    let first = steps[0][0];
    assert!(first.1 > 16, "the first step is the long prompt's, which pauses: {first:?}");
    let piece = |step: &Vec<(u32, u32)>| step.len() == 1 && step[0] == first;
    let short_steps: Vec<usize> =
        (0..steps.len()).filter(|&i| steps[i].iter().any(|s| s.0 != first.0)).collect();
    let (begun, ended) = (short_steps[0], *short_steps.last().unwrap());
    let paused = steps[begun..ended].iter().filter(|step| piece(step)).count();
    assert!(paused < pieces as usize / 2, "{paused} pieces ran beside the short request");
    let after = steps[ended..].iter().filter(|step| piece(step)).count();
    assert!(after > 0, "the long prompt's step was done before the short request: {steps:?}");
    assert_eq!(short_done.text, fresh_run(shape, &short, 5).text);
    assert_eq!(long_done.text, fresh_run(shape, &long, 20).text);
    e.consistent();
}

/// A model that pauses its wide steps reads a long prompt that comes while another
/// sequence generates in such steps too: a step of the prompt's rows alone, as wide as a
/// prompt read alone, whose pieces the generating sequence's rounds run between; both
/// answer as they do alone.
#[test]
fn a_long_prompt_beside_generation_is_read_in_wide_steps_that_pause() {
    let mut rng = Rng(14);
    let first = rng.prompt(10);
    let long = rng.prompt(240);
    let shape = |c: &mut SyntheticConfig| {
        c.own_rows = 16;
        c.pauses_wide_steps = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    // Per step: the rows of its widest segment and its segments.
    let seen: Arc<Mutex<Vec<(u32, u32)>>> = Arc::default();
    let observed = seen.clone();
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 4).with_delay(Duration::from_millis(1)).with_observer(move |view| {
            let widest = (0..view.segments()).map(|i| view.segment(i).n_rows).max().unwrap_or(0);
            observed.lock().unwrap().push((widest, view.segments()));
        })
    });
    let generating = start(&e.rt, request(&first, Some(400))).unwrap();
    let head = generating.wait_for_text(20);
    let before = seen.lock().unwrap().len();
    let long_done = run_one(&e.rt, request(&long, Some(20)));
    let after = seen.lock().unwrap().len();
    let generated = generating.finish();
    let steps: Vec<(u32, u32)> = seen.lock().unwrap()[before..after].to_vec();
    let wide: Vec<usize> = (0..steps.len()).filter(|&i| steps[i].0 > 16).collect();
    assert!(wide.len() >= 4, "the prompt's wide step ran in pieces: {steps:?}");
    assert!(wide.iter().all(|&i| steps[i].1 == 1), "a wide step has the prompt's rows alone");
    assert!(
        wide.windows(2).any(|pair| pair[1] > pair[0] + 1),
        "rounds ran between the pieces: {steps:?}"
    );
    assert_eq!(long_done.text, fresh_run(shape, &long, 20).text);
    assert_eq!(format!("{head}{}", generated.text), fresh_run(shape, &first, 400).text);
    e.consistent();
}

/// Long prompts that come together while nothing generates, on a model that reads a wide
/// prompt layer by layer (2026-11-25: the planner put two prompts into one step as wide as
/// a prompt read alone, which such a model refuses, and the engine failed): the prompt the
/// planner reads first is read alone in wide steps and the other after it, and a long
/// prompt that comes while another's wide step is paused waits for that step to be done
/// (`a_long_prompt_beside_a_paused_pass_waits_for_it_and_is_read_in_a_pass_of_its_own`).
/// No step wider than the own rows holds two prompts or runs beside a paused one (the
/// executor notes both), and every request answers as it does alone.
#[test]
fn long_prompts_that_come_together_are_read_one_at_a_time() {
    let mut rng = Rng(15);
    let (a, b, c, d) = (rng.prompt(240), rng.prompt(200), rng.prompt(220), rng.prompt(260));
    let shape = |c: &mut SyntheticConfig| {
        c.own_rows = 16;
        c.pauses_wide_steps = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    // Per step: its rows and its segments.
    let seen: Arc<Mutex<Vec<(u32, u32)>>> = Arc::default();
    let observed = seen.clone();
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 4).with_delay(Duration::from_millis(1)).with_observer(move |view| {
            observed.lock().unwrap().push((view.rows(), view.segments()));
        })
    });
    let first = start(&e.rt, request(&a, Some(20))).unwrap();
    let second = start(&e.rt, request(&b, Some(20))).unwrap();
    let (first, second) = (first.finish(), second.finish());
    assert_eq!(first.text, fresh_run(shape, &a, 20).text);
    assert_eq!(second.text, fresh_run(shape, &b, 20).text);
    let steps = seen.lock().unwrap().clone();
    assert!(steps.iter().any(|s| s.0 > 16 && s.1 == 1), "wide steps of one prompt: {steps:?}");
    assert!(steps.iter().all(|s| s.0 <= 16 || s.1 == 1), "{steps:?}");

    // A long prompt that comes while another's wide step is paused.
    let paused = e.snapshot().counters.steps_paused;
    let fourth = start(&e.rt, request(&d, Some(20))).unwrap();
    let deadline = Instant::now() + LIMIT;
    while e.snapshot().counters.steps_paused == paused {
        assert!(Instant::now() < deadline, "the step never paused");
        std::thread::sleep(Duration::from_micros(200));
    }
    let third = run_one(&e.rt, request(&c, Some(20)));
    let fourth = fourth.finish();
    assert_eq!(third.text, fresh_run(shape, &c, 20).text);
    assert_eq!(fourth.text, fresh_run(shape, &d, 20).text);
    e.consistent();
}

/// A prompt longer than the widest step, on a model that reads it layer by layer, is read in
/// the fewest steps of equal rows: 150 rows under a widest step of 64 in three steps of 50,
/// not 64, 64 and 22. A pass of a few rows brings every expert as a wide one does, and its
/// CPU share holds the device (#304: the last pass of a 33 689-row prompt on an RTX 4070 was
/// 921 rows and took 1.9 s of 17.6). The answer is the one of a fresh run.
#[test]
fn a_prompt_longer_than_a_pass_is_read_in_passes_of_equal_rows() {
    let mut rng = Rng(23);
    let prompt = rng.prompt(150);
    let shape = |c: &mut SyntheticConfig| {
        c.own_rows = 16;
        c.pauses_wide_steps = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    let seen: Arc<Mutex<Vec<u32>>> = Arc::default();
    let observed = seen.clone();
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 4)
            .with_observer(move |view| observed.lock().unwrap().push(view.rows()))
    });
    let done = run_one(&e.rt, request(&prompt, Some(4)));
    assert_eq!(done.text, fresh_run(shape, &prompt, 4).text);
    // A paused step runs again with the same rows: each wide step is seen once a piece.
    let wide: Vec<u32> = seen.lock().unwrap().iter().copied().filter(|r| *r > 16).collect();
    let (least, most) = (wide.iter().min().copied(), wide.iter().max().copied());
    assert!(most.zip(least).is_some_and(|(m, l)| m < 64 && m - l <= 1), "{wide:?}");
    e.consistent();
}

/// The same prompt on a model whose passes read experts from the drive is cut at the widest
/// step of 64 rows, the last one shorter: each pass reads the experts its rows pick from the drive, and a short
/// last one picks fewer (Flash-Next's prompt of 33 678 tokens read 101 GiB from the drive in
/// passes of 32 768 and 910 rows, 119 GiB in two of 16 839).
#[test]
fn a_prompt_whose_passes_read_the_drive_is_cut_at_the_widest_pass() {
    let mut rng = Rng(23);
    let prompt = rng.prompt(150);
    let shape = |c: &mut SyntheticConfig| {
        c.own_rows = 16;
        c.pauses_wide_steps = true;
        c.passes_read_the_drive = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    let seen: Arc<Mutex<Vec<u32>>> = Arc::default();
    let observed = seen.clone();
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 4)
            .with_observer(move |view| observed.lock().unwrap().push(view.rows()))
    });
    let done = run_one(&e.rt, request(&prompt, Some(4)));
    assert_eq!(done.text, fresh_run(shape, &prompt, 4).text);
    let wide: Vec<u32> = seen.lock().unwrap().iter().copied().filter(|r| *r > 16).collect();
    assert_eq!(wide.iter().max(), Some(&64), "{wide:?}");
    assert!(wide.iter().any(|r| *r < 64), "{wide:?}");
    e.consistent();
}

/// The rows of the prompt in slot `slot` that the steps in `steps` read in pieces: segments
/// of that slot of more than one row and at most `own` (a generating sequence's rounds have
/// one row here, `window_rows` being 1).
fn pieces_of(steps: &[Vec<(u32, u32)>], slot: u32, own: u32) -> Vec<u32> {
    let segments = steps.iter().flatten();
    segments.filter(|s| s.0 == slot && s.1 > 1 && s.1 <= own).map(|s| s.1).collect()
}

/// An engine on a model that reads a prompt wider than its 16 own rows layer by layer, in
/// steps that pause after every fortieth of their rows (a step takes 80 ms or more, so a
/// request sent while the first is held comes while it is paused, however busy the machine
/// is), whose steps an observer notes (per step, the slot and rows of each segment) and whose
/// first wide step is held behind a gate until the test opens it. `cache` is the model's
/// prefix cache, as for [`model`].
fn paused_pass_engine(
    shape: Shape,
    cache: Option<u64>,
    seen: &Arc<Mutex<Steps>>,
    gate: &Gate,
) -> Rig {
    let model = model(cache, shape);
    let observed = seen.clone();
    let closer = gate.clone();
    engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 40)
            .with_delay(Duration::from_millis(2))
            .with_gate(gate.clone())
            .with_observer(move |view| {
                let segments: Vec<(u32, u32)> = (0..view.segments())
                    .map(|i| view.segment(i))
                    .map(|s| (s.slot, s.n_rows))
                    .collect();
                let mut steps = observed.lock().unwrap();
                if !steps.iter().flatten().any(|s| s.1 > 16) && segments.iter().any(|s| s.1 > 16) {
                    closer.close();
                }
                steps.push(segments);
            })
    })
}

/// #165: a long prompt that comes while nothing generates and another prompt's pass (a
/// step read layer by layer) is paused waits for that pass, then is read in a pass of its
/// own; it is not read in pieces of the own rows beside the paused pass, each of which
/// brings about as many experts as a pass brings for all its rows (on Flash-Next with most
/// experts off the card two prompts of 8000 rows ran at 37 tokens a second each so, against
/// 1000 alone). Without a prefix cache the paused pass holds the prompt's last row too, so
/// its sequence has every cell, and the conductor took it for one that generates and read
/// the other prompt first. Both answer as they do alone.
#[test]
fn a_long_prompt_beside_a_paused_pass_waits_for_it_and_is_read_in_a_pass_of_its_own() {
    for cache in [Some(CHECKPOINT), None] {
        let mut rng = Rng(17);
        // The second is shorter: the planner reads it first.
        let (long, second) = (rng.prompt(240), rng.prompt(200));
        let shape: Shape = |c| {
            c.own_rows = 16;
            c.max_rows = 256;
            c.pauses_wide_steps = true;
        };
        let seen: Arc<Mutex<Steps>> = Arc::default();
        let gate = Gate::new();
        let e = paused_pass_engine(shape, cache, &seen, &gate);
        let first_run = start(&e.rt, request(&long, Some(10))).unwrap();
        let deadline = Instant::now() + LIMIT;
        while !seen.lock().unwrap().iter().flatten().any(|s| s.1 > 16) {
            assert!(Instant::now() < deadline, "the long prompt's pass never began");
            std::thread::sleep(Duration::from_micros(200));
        }
        // The pass is held in its first piece: the request comes while it is paused.
        let second_run = start(&e.rt, request(&second, Some(10))).unwrap();
        gate.open();
        let (first_done, second_done) = (first_run.finish(), second_run.finish());
        assert_eq!(first_done.text, fresh_run(shape, &long, 10).text);
        assert_eq!(second_done.text, fresh_run(shape, &second, 10).text);
        let steps = seen.lock().unwrap().clone();
        let first_slot = steps.iter().flatten().find(|s| s.1 > 16).unwrap().0;
        let second_slot = steps.iter().flatten().map(|s| s.0).find(|&s| s != first_slot).unwrap();
        // A pass of the second prompt's own; at most one step of the own rows (beside the
        // first prompt's last row, or its tail after the last checkpoint).
        assert!(
            steps.iter().flatten().any(|s| s.0 == second_slot && s.1 > 16),
            "cache {cache:?}: the second prompt had no pass: {steps:?}"
        );
        let pieces = pieces_of(&steps, second_slot, 16);
        assert!(
            pieces.len() <= 1,
            "cache {cache:?}: the second prompt in pieces {pieces:?}: {steps:?}"
        );
        e.consistent();
    }
}

/// #165 beside generation: a long prompt that comes while a generating sequence's rounds run
/// between the pieces of another prompt's paused pass waits for that pass too, and is read
/// in a pass of its own after it (until 2026-12-04 it was read in pieces of the own rows,
/// and the paused pass went on only once it was done). The short prompt that generates and
/// the two long ones answer as they do alone.
#[test]
fn a_long_prompt_beside_generation_and_a_paused_pass_waits_for_that_pass() {
    let mut rng = Rng(18);
    let (short, long, other) = (rng.prompt(10), rng.prompt(240), rng.prompt(200));
    let shape: Shape = |c| {
        c.own_rows = 16;
        c.max_rows = 256;
        c.pauses_wide_steps = true;
    };
    let seen: Arc<Mutex<Steps>> = Arc::default();
    let gate = Gate::new();
    let e = paused_pass_engine(shape, Some(CHECKPOINT), &seen, &gate);
    let generating = start(&e.rt, request(&short, Some(400))).unwrap();
    let head = generating.wait_for_text(5);
    let long_run = start(&e.rt, request(&long, Some(10))).unwrap();
    let deadline = Instant::now() + LIMIT;
    while !seen.lock().unwrap().iter().flatten().any(|s| s.1 > 16) {
        assert!(Instant::now() < deadline, "the long prompt's pass never began");
        std::thread::sleep(Duration::from_micros(200));
    }
    let other_run = start(&e.rt, request(&other, Some(10))).unwrap();
    gate.open();
    let (long_done, other_done) = (long_run.finish(), other_run.finish());
    let generated = generating.finish();
    assert_eq!(long_done.text, fresh_run(shape, &long, 10).text);
    assert_eq!(other_done.text, fresh_run(shape, &other, 10).text);
    assert_eq!(format!("{head}{}", generated.text), fresh_run(shape, &short, 400).text);
    let steps = seen.lock().unwrap().clone();
    // The slots in the order they first ran: the short prompt's, the long one's, the
    // third's.
    let mut order: Vec<u32> = Vec::new();
    for s in steps.iter().flatten() {
        if !order.contains(&s.0) {
            order.push(s.0);
        }
    }
    let long_slot = steps.iter().flatten().find(|s| s.1 > 16).unwrap().0;
    assert_eq!(order.len(), 3, "{steps:?}");
    assert_eq!(order[1], long_slot, "{steps:?}");
    let other_slot = order[2];
    assert!(
        steps.iter().flatten().any(|s| s.0 == other_slot && s.1 > 16),
        "the third prompt had no pass: {steps:?}"
    );
    let pieces = pieces_of(&steps, other_slot, 16);
    assert!(pieces.len() <= 1, "the third prompt was read in pieces {pieces:?}: {steps:?}");
    e.consistent();
}

/// A long prompt that comes while another's pass runs is said to the model as it takes its
/// slot, with the place where its own first pass begins: a model that reads something for each
/// token from the drive has it there when the pass begins. A prompt that a piece reads whole is
/// not said (its rows share a step with others'), and a request that leaves its slot is.
#[test]
fn the_first_pass_of_a_prompt_that_waits_is_said_when_it_takes_its_slot() {
    let mut rng = Rng(29);
    let (long, short, second) = (rng.prompt(240), rng.prompt(12), rng.prompt(150));
    let shape: Shape = |c| {
        c.own_rows = 16;
        c.max_rows = 64;
        c.pauses_wide_steps = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    let seen: Arc<Mutex<Vec<(u32, u64, u32)>>> = Arc::default();
    let gate = Gate::new();
    let (observed, closer) = (seen.clone(), gate.clone());
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 40).with_gate(gate.clone()).with_observer(move |view| {
            let mut steps = observed.lock().unwrap();
            for s in (0..view.segments()).map(|i| view.segment(i)).filter(|s| s.n_rows > 16) {
                if steps.is_empty() {
                    closer.close();
                }
                steps.push((s.slot, s.pos0 as u64, s.n_rows));
            }
        })
    });
    let first = start(&e.rt, request(&long, Some(4))).unwrap();
    let deadline = Instant::now() + LIMIT;
    while seen.lock().unwrap().is_empty() {
        assert!(Instant::now() < deadline, "the long prompt's pass never began");
        std::thread::sleep(Duration::from_micros(200));
    }
    let others = [&short, &second].map(|text| start(&e.rt, request(text, Some(4))).unwrap());
    gate.open();
    assert_eq!(first.finish().text, fresh_run(shape, &long, 4).text);
    for (run, text) in others.into_iter().zip([&short, &second]) {
        assert_eq!(run.finish().text, fresh_run(shape, text, 4).text);
    }
    let waits = model.waits();
    let said: Vec<(u32, u64, u32)> = (waits.iter())
        .filter_map(|wait| match *wait {
            SyntheticWait::Waits { slot, position, rows } => Some((slot, position, rows)),
            SyntheticWait::Left { .. } => None,
        })
        .collect();
    // The two long ones, each with the first pass that its slot ran.
    assert_eq!(said.len(), 2, "{waits:?}");
    let steps = seen.lock().unwrap().clone();
    for wait in &said {
        // Its slot and its first cell. The rows are said as far as they are known then: another
        // request may end before the pass begins and leave it room for more, never for less.
        let ran = steps.iter().find(|s| s.0 == wait.0).expect("its pass ran");
        assert_eq!((ran.0, ran.1), (wait.0, wait.1), "{waits:?} {steps:?}");
        assert!(wait.2 > 16 && wait.2 <= ran.2, "{waits:?} {steps:?}");
        assert!(waits.contains(&SyntheticWait::Left { slot: wait.0 }), "{waits:?}");
    }
    e.consistent();
}

/// Prompts that come together while nothing generates, such as the forks of a decision (one
/// text and a question each), on a model with few rows of its own that does not pause its
/// steps: they share steps within the own rows, and each answers as it does alone (the shape
/// of `feat/jev`'s test of a decision's forks, which met the refusal of a wider step of
/// several prompts on Flash-Next, 2026-11-25).
#[test]
fn prompts_that_come_together_share_steps_within_the_own_rows() {
    let mut rng = Rng(21);
    let text = rng.prompt(150);
    let prompts: Vec<String> = (0..6).map(|_| format!("{text}{}", rng.prompt(10))).collect();
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let seen: Arc<Mutex<Vec<(u32, u32)>>> = Arc::default();
    let observed = seen.clone();
    let e = engine_with(&model, config(256, 16), |host| {
        host.with_observer(move |view| {
            observed.lock().unwrap().push((view.rows(), view.segments()));
        })
    });
    let started: Vec<_> =
        prompts.iter().map(|prompt| start(&e.rt, request(prompt, Some(8))).unwrap()).collect();
    for (handle, prompt) in started.into_iter().zip(&prompts) {
        assert_eq!(handle.finish().text, fresh_run(shape, prompt, 8).text);
    }
    let steps = seen.lock().unwrap().clone();
    assert!(steps.iter().any(|s| s.1 > 1), "they shared steps: {steps:?}");
    assert!(steps.iter().all(|s| s.0 <= 16 || s.1 == 1), "{steps:?}");
    e.consistent();
}

/// A request whose step is paused can be cancelled: what it computed is not kept, the
/// model is told to give the step up, and the next request runs as it would alone.
#[test]
fn a_cancelled_request_gives_its_paused_step_up() {
    let mut rng = Rng(13);
    let long = rng.prompt(240);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 1000).with_delay(Duration::from_millis(1))
    });
    let handle = start(&e.rt, request(&long, Some(20))).unwrap();
    let deadline = Instant::now() + LIMIT;
    while e.snapshot().counters.steps_paused < 3 {
        assert!(Instant::now() < deadline, "the step never paused");
        std::thread::sleep(Duration::from_millis(1));
    }
    e.rt.cancel(handle.id);
    let run = handle.finish();
    assert_eq!(run.finish, ares_api::FinishReason::Cancelled);
    // The same prompt again: nothing of the cancelled one is cached past what it had
    // before its paused step.
    let again = e.ask(&long, 20);
    assert_eq!(again.run.text, fresh_run(shape, &long, 20).text);
    e.consistent();
}

/// The owner measures after a request whose step was paused ended: the first step that
/// measures gives the paused step up, and the record that said so stays the only one. The
/// steps of the next request give nothing up.
#[test]
fn the_steps_that_measure_give_up_a_paused_step_once() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut rng = Rng(16);
    let long = rng.prompt(240);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let measured = Arc::new(AtomicBool::new(false));
    let gave_up_after = Arc::new(AtomicBool::new(false));
    let (after, gave) = (measured.clone(), gave_up_after.clone());
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 1000).with_delay(Duration::from_millis(1)).with_observer(move |view| {
            if after.load(Ordering::SeqCst) && view.gives_up_paused() {
                gave.store(true, Ordering::SeqCst);
            }
        })
    });
    let handle = start(&e.rt, request(&long, Some(20))).unwrap();
    let deadline = Instant::now() + LIMIT;
    while e.snapshot().counters.steps_paused < 3 {
        assert!(Instant::now() < deadline, "the step never paused");
        std::thread::sleep(Duration::from_millis(1));
    }
    e.rt.cancel(handle.id);
    assert_eq!(handle.finish().finish, ares_api::FinishReason::Cancelled);
    e.rt.measure_prices().expect("the steps that measure run");
    measured.store(true, Ordering::SeqCst);
    let again = e.ask(&long, 20);
    assert_eq!(again.run.text, fresh_run(shape, &long, 20).text);
    assert!(
        !gave_up_after.load(Ordering::SeqCst),
        "a step after the measurement gave up a paused step that the measurement gave up"
    );
    e.consistent();
}

/// Two turns of a conversation: a prompt of 220 rows, then the prompt with the start of the
/// reply and more, which parts from the reply before its end (as a stop string cuts a reply
/// that the client then sends without it), so the end state lies behind the shared cells.
/// Returns the rows the second turn replayed, its answer and the engine.
fn two_turns(inside: bool, checkpoints: u64) -> (u64, Rig, String, Run) {
    let mut rng = Rng(29);
    let prompt = rng.prompt(220);
    let model = model(Some(CHECKPOINT), move |c: &mut SyntheticConfig| {
        c.max_rows = 256;
        c.own_rows = 16;
        c.inner_saves = inside;
    });
    let config = RuntimeConfig { checkpoint_prompt_interval: 4 * PAGE, ..config(256, checkpoints) };
    let e = engine(&model, config);
    let first = e.ask(&prompt, 6);
    let saved = e.snapshot().counters;
    let reply: String = first.run.text.chars().take(4).collect();
    let second = format!("{prompt}{reply}{}", rng.prompt(10));
    let again = e.ask(&second, 6);
    let after = e.snapshot().counters;
    assert_eq!(after.checkpoints_restored - saved.checkpoints_restored, 1);
    (after.replay_rows - saved.replay_rows, e, second, again.run)
}

/// A prompt read in one step that saves its checkpoints inside it leaves the next turn no
/// more to replay than steps cut at those checkpoints do, whatever number of checkpoints the
/// memory holds: the places are taken the latest first, and a later save pushes an earlier
/// one out as it would after a cut. (With the real model the places taken all at once kept
/// an earlier checkpoint and lost the anchor, which `ares-server`'s `real_cache` test guards:
/// this made-up model's budgets did not show it.)
#[test]
fn a_turn_after_saves_inside_a_step_replays_no_more_than_after_cut_steps() {
    for checkpoints in 1..=4 {
        let (cut, ..) = two_turns(false, checkpoints);
        let (inside, e, second, run) = two_turns(true, checkpoints);
        let shape = |c: &mut SyntheticConfig| {
            c.max_rows = 256;
            c.own_rows = 16;
            c.inner_saves = true;
        };
        assert_eq!(run.text, fresh_run(shape, &second, 6).text, "{checkpoints} checkpoints");
        // A model that saves inside its steps keeps its anchor at the page
        // boundary, which a model cut at its checkpoints moves to the end of
        // the prompt (less than a page further): the saves inside replay no
        // more than the cuts and that.
        assert!(
            inside <= cut + u64::from(PAGE),
            "{checkpoints} checkpoints: {inside} rows replayed after saves inside, {cut} after cuts"
        );
        e.consistent();
    }
}

/// A model that saves the state inside a step wider than its own rows (a prompt read layer
/// by layer) gets the checkpoints due inside the step's rows named in its record, and the
/// step is not cut there: they serve a later prompt as checkpoints at the end of steps do,
/// also when the step was paused between its pieces.
#[test]
fn checkpoints_inside_a_step_serve_a_later_prompt() {
    let mut rng = Rng(21);
    let prompt = rng.prompt(200);
    let later = format!("{}{}", head(&prompt, 150), rng.prompt(30));
    let shape = |c: &mut SyntheticConfig| {
        c.own_rows = 16;
        c.inner_saves = true;
    };
    for pieces in [1, 3] {
        let model = model(Some(CHECKPOINT), shape);
        let e = engine_with(&model, config(256, 16), |host| host.with_pauses(16, pieces));
        let first = e.ask(&prompt, 20);
        assert_eq!(first.run.text, fresh_run(shape, &prompt, 20).text, "pieces {pieces}");
        let c = e.snapshot().counters;
        // Steps of 64 rows with a checkpoint every 16 cells: three inside each.
        assert!(c.checkpoints_saved >= 9, "pieces {pieces}: {} checkpoints", c.checkpoints_saved);
        assert!(c.prefill_rows <= 200, "pieces {pieces}: {} rows", c.prefill_rows);
        let second = e.ask(&later, 20);
        assert_eq!(second.run.text, fresh_run(shape, &later, 20).text, "pieces {pieces}");
        assert!(second.report.cached_tokens >= 128, "{:?}", second.report);
        e.consistent();
    }
}

/// A model whose sequences keep nothing but a window of cells saves the state inside every step,
/// also one no wider than its own rows: a prompt is read in as few steps as without a cache, and
/// a later prompt finds the checkpoints as it finds those at the ends of steps.
#[test]
fn a_model_that_saves_inside_every_step_is_not_cut_at_its_checkpoints() {
    let mut rng = Rng(22);
    let prompt = rng.prompt(200);
    let later = format!("{}{}", head(&prompt, 150), rng.prompt(30));
    let steps = |inside: bool| {
        let shape = |c: &mut SyntheticConfig| c.inner_saves = inside;
        let e = engine(&model(Some(CHECKPOINT), shape), config(256, 16));
        let first = e.ask(&prompt, 20);
        assert_eq!(first.run.text, fresh_run(shape, &prompt, 20).text, "inside: {inside}");
        let c = e.snapshot().counters;
        assert!(c.checkpoints_saved >= 9, "inside: {inside}, {} checkpoints", c.checkpoints_saved);
        let second = e.ask(&later, 20);
        assert_eq!(second.run.text, fresh_run(shape, &later, 20).text, "inside: {inside}");
        assert!(second.report.cached_tokens >= 128, "{:?}", second.report);
        assert_eq!(second.report.replayed_rows, 0, "{:?}", second.report);
        e.consistent();
        c.steps
    };
    let (cut, inside) = (steps(false), steps(true));
    assert!(inside + 8 <= cut, "{inside} steps with saves inside, {cut} cut at checkpoints");
}

/// An agent's next turn right after the last (a short turn, then the whole conversation and a
/// long tool result): the end state of the short turn is saved with the next record, into the
/// one place there is, and the next turn restores it in that same record. Its rows are read in
/// one wide step whose checkpoints inside take places before the record is written, which
/// gives up the end state to make room: its save must still run before its restore. (Dropped
/// with the checkpoint, the restore read what the place held before, and on Flash-Next the
/// step failed: "the rows of slot 0 start at cell 650 and its sequence is at cell 512".)
#[test]
fn a_turn_that_restores_an_end_state_still_saved_with_its_record_gets_that_state() {
    let mut rng = Rng(31);
    let shape = |c: &mut SyntheticConfig| {
        c.max_rows = 256;
        c.own_rows = 16;
        c.inner_saves = true;
    };
    let model = model(Some(CHECKPOINT), shape);
    let e = engine(&model, config(256, 1));
    // Less than a page with the reply: no checkpoint but the end state's.
    let first = rng.prompt(10);
    let done = e.ask(&first, 6);
    assert_eq!(done.run.text, fresh_run(shape, &first, 6).text);
    let saved = e.snapshot().counters;
    assert_eq!(saved.checkpoints_saved, 1, "the end state is the one checkpoint");
    let second = format!("{first}{}{}", done.run.text, rng.prompt(150));
    let again = e.ask(&second, 6);
    let after = e.snapshot().counters;
    assert_eq!(after.checkpoints_restored - saved.checkpoints_restored, 1);
    assert_eq!(again.report.replayed_rows, 0, "{:?}", again.report);
    assert_eq!(again.run.text, fresh_run(shape, &second, 6).text);
    e.consistent();
}

/// Pages a model keeps in host memory (from page 4 on, [`FarPages`]: the K and V of a context
/// beyond VRAM) that only the prompt cache holds once their request ended are weighed against the
/// tier of experts (#501). Where the experts spare more, the pages give the tier their memory
/// (the owner, 2026-11-22 and 2026-12-06, #200), and the next request with the same prompt finds
/// those in VRAM alone; where a prompt read again would cost more, or the tier wants little, they
/// stay and it finds the whole prompt. The answers are the same in every case.
#[test]
fn far_pages_of_a_finished_request_give_way_to_experts_that_spare_more() {
    let mut rng = Rng(31);
    let prompt = rng.prompt(10 * PAGE as usize + 3);
    let other = rng.prompt(10 * PAGE as usize + 3);
    let mut texts = Vec::new();
    // What a byte of the experts spares a step, in seconds, for a tier that wants all the RAM.
    for (experts, stays) in [(Some(1.0), false), (Some(1e-30), true), (None, true)] {
        let model = model(Some(CHECKPOINT), |c| {
            c.far_pages = Some(FarPages { first: 4, page_bytes: 1 << 20 });
        });
        let ram = PinnedRam::new(64 << 20);
        if let Some(spared) = experts {
            ram.want_experts(1 << 40, 0);
            let slots = [(1u64 << 40, spared)].into();
            ram.set_experts_worth(Some(ExpertsWorth { slots, drive: 0.0 }));
        }
        let books = ram.clone();
        let e = engine_with(&model, config(64, 4), move |host| host.with_ram(books));
        let first = e.ask(&prompt, 4);
        // Another conversation is used after it. One more turn of the conductor's loop, which
        // trims between steps.
        let second = e.ask(&other, 4);
        let _ = e.ask(&other, 1);
        // Pages beyond the first four of the pool (the model's far pages are the pool's pages
        // from number 4 on, whatever their place in a text).
        let far = ram.context_cached();
        let case = format!("experts {experts:?}: {far}");
        if stays {
            assert!(far >= 12 << 20, "the far pages stayed, {case}");
            assert!(ram.context_kept() >= 12 << 20, "they rank above the experts, {case}");
        } else {
            assert_eq!(far, 0, "the tier took their memory, {case}");
        }
        for (prompt, before) in [(&other, &second), (&prompt, &first)] {
            let again = e.ask(prompt, 4);
            let found = again.run.usage.cached_prompt_tokens;
            assert_eq!(found >= 10 * PAGE, stays, "{found} found, {case}");
            assert_eq!(again.run.text, before.run.text, "{case}");
        }
        texts.push(first.run.text);
        e.consistent();
    }
    assert!(texts.iter().all(|text| *text == texts[0]));
}

/// A model that keeps the pages from `first` on in host memory, and moves pages at a price of
/// `copy` seconds each, where a cell there costs a decode row a microsecond.
fn with_far(first: u32, copy: f64) -> Arc<SyntheticModel> {
    model(Some(CHECKPOINT), |c| {
        c.far_pages = Some(FarPages { first, page_bytes: 256 });
        c.far_price = Some(FarPrice { cell: 1e-6, read_cells: 1 << 20, copy });
        c.durable = Some(1);
    })
}

/// The pages in VRAM (the first 16 of the pool) are an idle conversation's, so the next request
/// starts beyond them. As it decodes, its pages change places with the idle ones, at most as fast
/// as its reads beyond VRAM pay for the copies; when the idle conversation goes on it gets its
/// pages back the same way, and finds all of its text. The answers are those without a cache.
#[test]
fn pages_of_a_sequence_that_decodes_change_places_with_idle_ones() {
    let mut rng = Rng(77);
    let prompts: Vec<String> = (0..2).map(|_| rng.prompt(15 * PAGE as usize + 3)).collect();
    // A step of the second request loses about 15 pages x 8 cells x 1 us = 0.12 ms.
    let model = with_far(16, 0.12e-3);
    let e = engine(&model, config(64, 16));
    let near = |e: &Rig| e.snapshot().counters.pages_brought_near;
    let first = e.ask(&prompts[0], 4);
    assert_eq!(near(&e), 0, "all its pages were in VRAM");
    let second = e.ask(&prompts[1], 40);
    let came = near(&e);
    // Half a pair of copies a step: 13 pages or so in the first 26 steps, then fewer are far. A
    // copy counts at the time the last took, so a busy machine moves fewer.
    assert!((1..=20).contains(&came), "{came} pages came into VRAM");
    assert_eq!(second.run.text, fresh(&prompts[1], 40));
    let again = e.ask(&(prompts[0].clone() + &first.run.text + "x"), 40);
    assert!(again.run.usage.cached_prompt_tokens >= 15 * PAGE, "{:?}", again.run.usage);
    assert!(near(&e) > came, "none of its pages came back");
    assert_eq!(again.run.text, fresh(&(prompts[0].clone() + &first.run.text + "x"), 40));
    e.consistent();
}

/// Idle conversations have filled the pool, and the one in VRAM was used last, so that growth takes
/// pages beyond it: the page a change of places needs is the one the next growth takes anyway, and
/// the pages move all the same.
#[test]
fn pages_change_places_in_a_pool_without_a_free_page() {
    let mut rng = Rng(79);
    let prompts: Vec<String> = (0..9).map(|_| rng.prompt(15 * PAGE as usize + 3)).collect();
    let e = engine(&with_far(16, 1e-6), config(64, 32));
    for prompt in prompts[..8].iter().chain(&prompts[..1]) {
        let _ = e.ask(prompt, 4);
    }
    let before = e.snapshot();
    let last = e.ask(&prompts[8], 100);
    let after = e.snapshot();
    let given = after.counters.cache_pages_evicted - before.counters.cache_pages_evicted;
    assert!(given > 0, "the pool was full");
    let came = after.counters.pages_brought_near - before.counters.pages_brought_near;
    assert!(came >= 1, "{came} pages came into VRAM");
    // What it takes for its own cells (22 pages) and one ahead of them.
    assert!(given <= 23, "{given} pages given up");
    assert_eq!(last.run.text, fresh(&prompts[8], 100));
    e.consistent();
}

/// One agent whose conversation outgrows VRAM turn by turn: only the partly used pages at which
/// its earlier turns ended are idle there, and those do not move. No step looks for a page to
/// change places with.
#[test]
fn an_agent_that_outgrows_vram_by_itself_looks_for_no_page_to_move() {
    let mut rng = Rng(80);
    let model = with_far(16, 1e-6);
    let e = engine(&model, config(128, 32));
    let mut text = rng.prompt(10 * PAGE as usize + 3);
    for _ in 0..8 {
        let turn = e.ask(&text, 20);
        text += &turn.run.text;
        text += &rng.prompt(9);
    }
    assert!(text.len() > 20 * PAGE as usize, "it lies beyond VRAM too");
    let s = e.snapshot();
    assert_eq!((s.counters.pages_brought_near, model.far_pages_asked()), (0, 0));
    e.consistent();
}

/// A reply too short to pay for a copy moves nothing, and neither does a model that measured no
/// price.
#[test]
fn a_reply_too_short_to_pay_for_the_copies_moves_no_page() {
    let mut rng = Rng(78);
    let prompts: Vec<String> = (0..2).map(|_| rng.prompt(15 * PAGE as usize + 3)).collect();
    let e = engine(&with_far(16, 1e-3), config(64, 16));
    let _ = e.ask(&prompts[0], 4);
    let short = e.ask(&prompts[1], 8);
    assert_eq!(e.snapshot().counters.pages_brought_near, 0);
    assert_eq!(short.run.text, fresh(&prompts[1], 8));
    e.consistent();
}

// --- the progress of a prompt ------------------------------------------------

/// A prompt read in many steps hears how far it has got after each of them, from
/// nothing to all of it, before its first text; a prompt the cache holds most of
/// begins at the cached tokens, and the replay that rebuilds the state counts as
/// work, so the count still rises step by step.
#[test]
fn a_prompt_hears_its_progress_step_by_step_from_what_the_cache_gave() {
    let mut rng = Rng(41);
    let prompt = rng.prompt(200);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    let (first, progress) = start(&e.rt, request(&prompt, Some(8))).unwrap().finish_with_progress();
    assert_eq!(first.usage.cached_prompt_tokens, 0);
    let said: Vec<u32> = progress.iter().map(|p| p.processed).collect();
    // The steps end at the checkpoints, every page: a report after each.
    assert!(said.len() >= 200 / PAGE as usize, "{said:?}");
    assert_eq!((said[0], *said.last().unwrap()), (0, 200), "{said:?}");
    assert!(progress.iter().all(|p| p.total == 200 && p.cached == 0));
    let longer = format!("{prompt}{}", rng.prompt(60));
    let (again, progress) = start(&e.rt, request(&longer, Some(8))).unwrap().finish_with_progress();
    let cached = again.usage.cached_prompt_tokens;
    assert!(cached >= 192, "{:?}", again.usage);
    let said: Vec<u32> = progress.iter().map(|p| p.processed).collect();
    assert_eq!((said[0], *said.last().unwrap()), (cached, 260), "{said:?}");
    assert!(said.len() >= 3, "the rest was read in steps of a page: {said:?}");
    e.consistent();
}

/// A prompt the model reads in one step that pauses (a pass) hears the share of the
/// pass done at every pause, where a count of rows done would not move until its end.
#[test]
fn a_paused_pass_reports_the_share_it_has_done() {
    let mut rng = Rng(42);
    let prompt = rng.prompt(60);
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let config = RuntimeConfig { checkpoint_prompt_interval: 64 * PAGE, ..paused_config() };
    let e = engine_with(&model, config, |host| host.with_pauses(16, 4).with_shares());
    let (run, progress) = start(&e.rt, request(&prompt, Some(8))).unwrap().finish_with_progress();
    assert_eq!(run.text, fresh_run(shape, &prompt, 8).text, "as without pauses");
    let said: Vec<u32> = progress.iter().map(|p| p.processed).collect();
    // The pass is the first 59 rows (the step ends at the prompt's anchor, one
    // cell before its end, where the cache keeps a checkpoint): the start, a
    // report at each of its three pauses (a quarter of its rows more each,
    // rounded), its end, and the end of the step of the last row.
    assert_eq!(said, [0, 15, 30, 44, 59, 60]);
    e.consistent();
}

/// A step of a prompt that runs long reports how far it has got while it runs, about
/// once a second, from a model that says so ([`ares_runtime::Executor::step_share`]),
/// also when the model says nothing for its first second (Flash-Next's first piece of
/// a pass after a load waits for the drive).
#[test]
fn a_long_step_reports_its_share_while_it_runs() {
    let mut rng = Rng(43);
    let prompt = rng.prompt(40);
    let model = model(Some(CHECKPOINT), |_| {});
    let config = RuntimeConfig { checkpoint_prompt_interval: 64 * PAGE, ..config(256, 16) };
    let e = engine_with(&model, config, |host| {
        host.with_step_cost(|rows| Duration::from_millis(if rows > 8 { 3600 } else { 1 }))
            .with_shares_after(Duration::from_millis(1500))
    });
    let (_, progress) = start(&e.rt, request(&prompt, Some(4))).unwrap().finish_with_progress();
    let said: Vec<u32> = progress.iter().map(|p| p.processed).collect();
    // The long step is the first 39 rows (it ends at the prompt's anchor, one
    // cell before its end): the start, nothing after one second (the model says
    // nothing yet), two reports after two and three (as far as the share of its
    // time), its end, and the end of the step of the last row.
    assert_eq!(said.len(), 5, "{said:?}");
    assert_eq!((said[0], said[3], said[4]), (0, 39, 40), "{said:?}");
    assert!((18..=25).contains(&said[1]) && (29..=36).contains(&said[2]), "{said:?}");
    let elapsed: Vec<u128> = progress.iter().map(|p| p.elapsed.as_millis()).collect();
    assert!(elapsed[1] >= 2000 && elapsed[2] >= 3000 && elapsed[3] >= 3600, "{elapsed:?}");
    e.consistent();
}

/// The steps that measure the price of a step after the start ([`Runtime::measure_prices`],
/// #70) take pages of the pool that nobody holds, and give them back: what the cache holds of a
/// prompt read before them is found after them, whole.
#[test]
fn the_steps_that_measure_the_prices_leave_what_the_cache_holds() {
    let prompt = Rng(11).prompt(100);
    let model = model(Some(CHECKPOINT), |_| {});
    let e = engine(&model, config(256, 16));
    let first = e.ask(&prompt, 40);
    e.rt.measure_prices().unwrap();
    assert!(e.snapshot().calibration.is_some());
    let second = e.ask(&prompt, 40);
    assert_eq!(second.run.usage.cached_prompt_tokens, 99);
    assert_eq!(second.run.text, first.run.text);
    e.consistent();
}

/// Follow-ups of one history, each with a message of its own, while the prompt cache has no
/// more than its floor (a tier of experts that wants all the RAM there is; #198, the 35B where
/// its history's far pages stayed and one place was left: every follow-up after the first replayed
/// all of the history). The floor keeps the newest checkpoint and the one its request resumed from
/// (the owner, 2026-12-06), beside one for each sequence that runs, so that a conversation that goes on and one that forks
/// from the same history both resume near its end. With one place the first follow-up's own
/// checkpoints took it from the history's end, and the second and third replayed all 209 rows.
#[test]
fn follow_ups_of_one_history_resume_near_its_end_at_the_floor_of_places() {
    let model = model(Some(CHECKPOINT), |_| {});
    let ram = PinnedRam::new(1 << 30);
    ram.want_experts(1 << 40, 0);
    let books = ram.clone();
    let config = RuntimeConfig { max_slots: 1, ..config(256, 64) };
    let e = engine_with(&model, config, move |host| host.with_ram(books));
    let history = text_of(36, 200);
    let answer = e.ask(&history, 10);
    let shared = format!("{history}{}", answer.run.text);
    let mut found = Vec::new();
    for k in 0..3 {
        let turn = format!("{shared}{}", text_of(37 + k, 30));
        let got = e.ask(&turn, 10);
        assert_eq!(got.run.text, fresh(&turn, 10), "follow-up {k}");
        found.push((got.report.cached_tokens, got.report.replayed_rows));
    }
    // The floor's places, which the books lock in a chunk of their own: no more.
    assert!(ram.checkpoints() <= 3 * CHECKPOINT, "{} at the floor", ram.checkpoints());
    // Each finds the history and replays at most the rows after its end (the reply's).
    for (k, (cached, replayed)) in found.iter().enumerate() {
        assert!(*cached >= 200, "follow-up {k} found the history: {found:?}");
        assert!(*replayed <= 2 * PAGE, "follow-up {k} replayed {replayed}: {found:?}");
    }
    e.consistent();
}

/// A check that finds a sequence's state wrong in a step ends its request alone (#291), and
/// nothing of that state stays in the cache: the checkpoint at the end of its prompt, whose
/// copy ran with the record of that step, is given up, so a later prompt that goes on from
/// the same text replays its rows from the cached pages and answers as an engine without a
/// cache does, and the oracle finds every page and place right.
#[test]
fn a_sequence_that_a_check_finds_wrong_leaves_no_checkpoint_of_that_state() {
    let model = model(Some(CHECKPOINT), |_| {});
    // Checkpoints at the ends of prompts only: the one at this prompt's end is the one the
    // fault is to give up.
    let config = RuntimeConfig {
        checkpoint_prompt_interval: 1 << 20,
        checkpoint_generation_interval: 1 << 20,
        ..config(256, 16)
    };
    // The prompt's two steps, and the window after them, whose record carries the copy of
    // the checkpoint at the prompt's end: the check fails there.
    let e = engine_with(&model, config, |host| host.faulting_on(1, 2));
    let prompt = format!("\u{1}{}", text_of(41, 100));
    let request = request(&prompt, Some(20));
    let failed = start(&e.rt, request).unwrap().failure();
    assert!(failed.to_string().contains("hold token 1"), "{failed}");
    let next = format!("{prompt}{}", text_of(42, 7));
    let got = e.ask(&next, 1);
    assert_eq!(got.run.text, fresh(&next, 1));
    assert!(got.report.cached_tokens >= 96, "the pages of the prompt stay: {:?}", got.report);
    assert!(got.report.replayed_rows > 0, "no checkpoint at the prompt's end: {:?}", got.report);
    e.consistent();
}

/// As above with a model that drafts with its own drafter (#291): the copy of a checkpoint
/// of the reply goes out with the record of the step that only drafts, and the check runs in
/// the round after it, as the mixture's n-gram feed does. That checkpoint goes all the same.
/// Until 2026-12-14 the cache kept the saves of the record written last only, the round's,
/// and the checkpoint stayed.
#[test]
fn a_sequence_found_wrong_after_its_drafts_leaves_no_checkpoint_of_that_state() {
    let model = model(Some(CHECKPOINT), repeating);
    let config = RuntimeConfig { window_rows: 8, ..config(256, 16) };
    let e = engine_with(&model, config, |host| {
        host.faulting_after_drafted_save(1).with_delay(Duration::from_micros(200))
    });
    let prompt = format!("\u{1}{}", text_of(41, 100));
    let failed = start(&e.rt, request(&prompt, Some(300))).unwrap().failure();
    assert!(failed.to_string().contains("hold token 1"), "{failed}");
    let s = e.snapshot();
    assert!(s.counters.model_draft_steps >= 1 && s.counters.requests_faulted == 1, "{s}");
    assert!(s.counters.checkpoints_forgotten >= 1, "the drafts' checkpoint stayed: {s}");
    let next = format!("{prompt}{}", text_of(42, 7));
    assert_eq!(e.ask(&next, 12).run.text, fresh_run(repeating, &next, 12).text);
    e.consistent();
}

/// A step that a model pauses between two of its pieces, whose sequence a check finds wrong,
/// is given up with its request (#291): the next record says so, and a request beside it and
/// the same prompt read afresh afterwards answer as without a cache.
#[test]
fn a_paused_step_whose_sequence_is_wrong_is_given_up_with_its_request() {
    let shape = |c: &mut SyntheticConfig| c.own_rows = 16;
    let model = model(Some(CHECKPOINT), shape);
    let e = engine_with(&model, paused_config(), |host| {
        host.with_pauses(16, 4).faulting_on(1, 0).with_delay(Duration::from_millis(1))
    });
    let long = text_of(43, 200);
    let doomed = start(&e.rt, request(&format!("\u{1}{long}"), Some(20))).unwrap();
    let beside = start(&e.rt, request(&text_of(44, 30), Some(20))).unwrap();
    let failed = doomed.failure();
    assert!(failed.to_string().contains("hold token 1"), "{failed}");
    assert_eq!(beside.finish().text, fresh_run(shape, &text_of(44, 30), 20).text);
    let again = e.ask(&long, 20);
    assert_eq!(again.run.text, fresh_run(shape, &long, 20).text);
    let s = e.snapshot();
    assert!(s.counters.steps_paused >= 1 && s.counters.requests_faulted == 1, "{s}");
    e.consistent();
}

/// A branched tree commit on the conductor and the host executor: a tree
/// whose greedy path leaves the best-first spine is accepted at depth 2, its
/// multi-row path commits the cells and state at canonical positions, and the
/// answer is the undrafted text.
#[test]
fn a_branched_tree_commit_settles_its_path_like_a_chain() {
    fn shape(c: &mut SyntheticConfig) {
        repeating(c);
        c.mtp_accuracy = vec![1.0; 7];
    }
    let model = model(Some(CHECKPOINT), shape);
    let cfg = RuntimeConfig { window_rows: 8, warm_up: false, ..config(512, 64) };
    let e = engine_with(&model, cfg, |host| host.with_pool(512, PAGE).with_branch_trees());
    e.rt.measure_drafts(Some((ares_runtime::DrafterKind::Mtp, 3)));
    let mut rng = Rng(31);
    for i in 0..6 {
        let prompt = rng.prompt(40 + i * 7);
        let said = e.ask(&prompt, 24);
        assert_eq!(said.run.text, fresh_run(shape, &prompt, 24).text, "prompt {i}");
    }
    let counters = e.snapshot().counters;
    e.rt.measure_drafts(None);
    assert!(counters.tree_windows > 0, "no tree ran: {counters:?}");
    assert!(counters.tree_branches > 0, "no branch off the spine was accepted: {counters:?}");
    assert!(counters.drafts_accepted_at[1][1] > 0, "no second draft was accepted: {counters:?}");
    // The trees are two deep: a path that reached the second depth tested no third one, and a
    // path that stopped at a node with no child tested no deeper one (the account of the
    // drafter's positions counted a rejection one depth beyond the path wherever the tree had
    // nodes at all).
    assert_eq!(
        counters.drafts_tested_at[1][2..].iter().sum::<u64>(),
        0,
        "a depth no tree has was tested: {counters:?}"
    );
    e.consistent();
    e.rt.shutdown();
}

/// Several sequences whose draft trees all branch share the branch state slots of their step:
/// a model with fewer slots than the trees want together has the last of them verify a tree
/// that needs none (a chain) and no step is written that needs more slots than the model has.
/// Each tree alone fits the slots; their sum, written as bases of one step, did not (the
/// engine failed with "a step's draft trees need N branch slots").
#[test]
fn the_draft_trees_of_one_step_share_the_branch_slots_the_model_has() {
    fn shape(c: &mut SyntheticConfig) {
        repeating(c);
        c.mtp_accuracy = vec![1.0; 7];
        c.tree_slots = Some(1);
    }
    let model = model(Some(CHECKPOINT), shape);
    let cfg = RuntimeConfig { window_rows: 8, warm_up: false, ..config(1024, 64) };
    let e = engine_with(&model, cfg, |host| host.with_pool(1024, PAGE).with_branch_trees());
    e.rt.measure_drafts(Some((ares_runtime::DrafterKind::Mtp, 3)));
    let mut rng = Rng(53);
    let prompts: Vec<String> = (0..4).map(|i| rng.prompt(40 + i * 7)).collect();
    let runs: Vec<_> =
        prompts.iter().map(|p| start(&e.rt, request(p, Some(24))).unwrap()).collect();
    for (i, run) in runs.into_iter().enumerate() {
        assert_eq!(run.finish().text, fresh_run(shape, &prompts[i], 24).text, "prompt {i}");
    }
    let counters = e.snapshot().counters;
    e.rt.measure_drafts(None);
    assert!(counters.tree_windows > 0, "no tree ran: {counters:?}");
    assert_eq!(counters.requests_faulted, 0, "{counters:?}");
    e.consistent();
    e.rt.shutdown();
}

/// The rows of a draft tree carry the scales of their request's adapters as every other row
/// does. The writer of a tree's rows left them out, and the engine stopped at the first tree of a
/// model with an adapter: a step's record holds one scale per adapter and row.
#[test]
fn the_rows_of_a_draft_tree_carry_the_scales_of_the_adapters() {
    let mut synthetic = SyntheticConfig::small(Split::Single, 1);
    synthetic.context_length = 512;
    repeating(&mut synthetic);
    synthetic.mtp_accuracy = vec![1.0; 7];
    let model = Arc::new(SyntheticModel::new(synthetic).unwrap().with_lora(&[1.0, 0.5]));
    let cfg = RuntimeConfig { window_rows: 8, warm_up: false, ..config(512, 64) };
    // The rows of draft trees that ran, and the first row with other scales than the request's.
    let seen: Arc<Mutex<(u32, Option<String>)>> = Arc::default();
    let watched = seen.clone();
    let e = engine_with(&model, cfg, move |host| {
        host.with_pool(512, PAGE).with_branch_trees().with_observer(move |view| {
            let mut seen = watched.lock().unwrap();
            for i in 0..view.segments() {
                let segment = view.segment(i);
                for row in segment.row0..segment.row0 + segment.n_rows {
                    let scales = [0, 1].map(|adapter| view.lora_scale(row, adapter));
                    if scales != [Some(1.0), Some(0.5)] {
                        seen.1.get_or_insert(format!("row {row} of {segment:?}: {scales:?}"));
                    }
                    seen.0 += u32::from(view.tree(i));
                }
            }
        })
    });
    e.rt.measure_drafts(Some((ares_runtime::DrafterKind::Mtp, 3)));
    let prompt = Rng(31).prompt(40);
    e.ask(&prompt, 24);
    e.rt.measure_drafts(None);
    let (tree_rows, wrong) = seen.lock().unwrap().clone();
    assert!(tree_rows > 0, "no tree ran");
    assert_eq!(wrong, None);
    e.rt.shutdown();
}

/// A tree window whose model left a row without what it would have waited
/// for: no child at or below the first inexact row is accepted, the window is
/// counted as left, and the answer is the undrafted text.
#[test]
fn a_tree_commit_accepts_no_child_below_an_inexact_row() {
    fn shape(c: &mut SyntheticConfig) {
        repeating(c);
        c.mtp_accuracy = vec![1.0; 7];
    }
    let model = model(Some(CHECKPOINT), shape);
    let cfg = RuntimeConfig { window_rows: 8, warm_up: false, ..config(512, 64) };
    let e = engine_with(&model, cfg, |host| {
        host.with_pool(512, PAGE).with_branch_trees().leaving(|_, row| row >= 1)
    });
    e.rt.measure_drafts(Some((ares_runtime::DrafterKind::Mtp, 3)));
    let mut rng = Rng(37);
    for i in 0..4 {
        let prompt = rng.prompt(40 + i * 5);
        let said = e.ask(&prompt, 20);
        assert_eq!(said.run.text, fresh_run(shape, &prompt, 20).text, "prompt {i}");
    }
    let counters = e.snapshot().counters;
    e.rt.measure_drafts(None);
    assert!(counters.tree_windows > 0, "no tree ran: {counters:?}");
    assert!(counters.windows_left > 0, "no inexact window was counted: {counters:?}");
    assert_eq!(
        counters.tree_branches, 0,
        "a branch below an inexact row was accepted: {counters:?}"
    );
    assert_eq!(
        counters.drafts_accepted_at[1][0], 0,
        "an inexact tree row was accepted: {counters:?}"
    );
    e.consistent();
    e.rt.shutdown();
}

/// A prompt read in many steps beside clients that always have a short one ready: the later
/// prompts that go ahead of it have about as many rows as it has, all its steps together. Until
/// 2026-12-25 the count began anew with each step, and the sum grew with the square of the
/// length: 13 767 rows went ahead of these 2000 between the first step and the last.
#[test]
fn what_goes_ahead_of_a_prompt_of_many_steps_is_bounded_by_its_length() {
    let mut rng = Rng(77);
    let long = rng.prompt(2000);
    let texts: Vec<Vec<String>> =
        (0..3).map(|_| (0..400).map(|_| rng.prompt(40)).collect()).collect();
    for pauses_wide_steps in [true, false] {
        let shape = |c: &mut SyntheticConfig| {
            c.own_rows = 16;
            c.max_rows = 256;
            c.pauses_wide_steps = pauses_wide_steps;
            c.context_length = 4096;
        };
        let model = model(Some(CHECKPOINT), shape);
        // Per segment: its slot, its first position and its rows.
        let seen: Arc<Mutex<Vec<(u32, u64, u32)>>> = Arc::default();
        let observed = seen.clone();
        let e = engine_with(&model, paused_config(), |host| {
            host.with_delay(Duration::from_millis(1)).with_observer(move |view| {
                let segments = (0..view.segments()).map(|i| view.segment(i));
                let mut steps = observed.lock().unwrap();
                steps.extend(segments.map(|s| (s.slot, s.pos0 as u64, s.n_rows)));
            })
        });
        let done = std::sync::atomic::AtomicBool::new(false);
        let answer = std::thread::scope(|scope| {
            for own in &texts {
                let (rt, done) = (&e.rt, &done);
                scope.spawn(move || {
                    let left = own.iter().take_while(|_| !done.load(Ordering::SeqCst));
                    left.for_each(|text| drop(run_one(rt, request(text, Some(1)))));
                });
            }
            std::thread::sleep(Duration::from_millis(50));
            let answer = start(&e.rt, request(&long, Some(1))).unwrap().finish();
            done.store(true, Ordering::SeqCst);
            answer
        });
        assert_eq!(answer.text, fresh_run(shape, &long, 1).text);
        let steps = seen.lock().unwrap().clone();
        let last = steps.iter().rposition(|s| s.1 > 200).unwrap();
        let slot = steps[last].0;
        let first = steps[..last].iter().rposition(|s| s.0 == slot && s.1 == 0).unwrap();
        let own = steps[first..=last].iter().filter(|s| s.0 == slot).count();
        assert!(own >= 8, "the long prompt was read in {own} steps");
        let others = steps[first..=last].iter().filter(|s| s.0 != slot && s.2 > 1);
        let others: u32 = others.map(|s| s.2).sum();
        // Its own length, and what was in the slots when it came.
        assert!(others <= 2000 + 3 * 40, "{others} rows went ahead of its 2000");
        e.consistent();
    }
}

/// An engine whose passes pause after every fortieth of their rows, with the segments (slot and
/// rows) of its steps, that is held in the first piece of each pass whose rows `held` names,
/// until the gate opens.
fn held_passes(shape: Shape, held: &'static [u32], seen: &Arc<Mutex<Steps>>, gate: &Gate) -> Rig {
    let (observed, closer) = (seen.clone(), gate.clone());
    engine_with(&model(None, shape), paused_config(), |host| {
        host.with_pauses(16, 40)
            .with_delay(Duration::from_millis(2))
            .with_gate(gate.clone())
            .with_observer(move |view| {
                let segments: Vec<(u32, u32)> = (0..view.segments())
                    .map(|i| view.segment(i))
                    .map(|s| (s.slot, s.n_rows))
                    .collect();
                let mut steps = observed.lock().unwrap();
                let new = |s: &&(u32, u32)| {
                    held.contains(&s.1) && !steps.iter().flatten().any(|old| old == *s)
                };
                if segments.iter().any(|s| new(&s)) {
                    closer.close();
                }
                steps.push(segments);
            })
    })
}

/// Waits until a step has run a part of `rows` rows.
fn wait_for_rows(seen: &Arc<Mutex<Steps>>, rows: u32) {
    let deadline = Instant::now() + LIMIT;
    while !seen.lock().unwrap().iter().flatten().any(|s| s.1 == rows) {
        assert!(Instant::now() < deadline, "no step had {rows} rows");
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// A short request that comes while a pass is paused is answered between its pieces, also when
/// another long prompt waits, which has the earlier turn, and when the paused prompt itself
/// waited behind so many rows that its turn is the earlier one. (Until 2026-12-25 the waiting
/// prompt's turn was asked: too long to run beside the pass, it held the short one until its
/// own pass had begun.)
#[test]
fn a_short_request_beside_a_paused_pass_is_read_whatever_else_waits() {
    for waited in [false, true] {
        let mut rng = Rng(78);
        let (x, before, paused, waiting, short) =
            (rng.prompt(120), rng.prompt(100), rng.prompt(105), rng.prompt(108), rng.prompt(12));
        let shape: Shape = |c| {
            c.own_rows = 16;
            c.max_rows = 256;
            c.pauses_wide_steps = true;
        };
        let seen: Arc<Mutex<Steps>> = Arc::default();
        let gate = Gate::new();
        let e = held_passes(shape, &[120, 105], &seen, &gate);
        let ask = |text: &str, tokens| start(&e.rt, request(text, Some(tokens))).unwrap();
        let mut runs = vec![(ask(&x, 200), &x, 200)];
        wait_for_rows(&seen, 120);
        if waited {
            runs.push((ask(&before, 4), &before, 4));
        }
        runs.push((ask(&paused, 4), &paused, 4));
        runs.push((ask(&waiting, 4), &waiting, 4));
        gate.open();
        wait_for_rows(&seen, 105);
        runs.push((ask(&short, 4), &short, 4));
        gate.open();
        for (run, text, tokens) in runs {
            assert_eq!(run.finish().text, fresh_run(shape, text, tokens).text);
        }
        let steps = seen.lock().unwrap().clone();
        let has = |rows: u32| move |step: &Vec<(u32, u32)>| step.iter().any(|s| s.1 == rows);
        let read = steps.iter().position(has(12)).expect("the short prompt in one piece");
        let left = steps[read..].iter().filter(|step| has(105)(step)).count();
        assert!(left > 20, "waited {waited}: {left} pieces of the pass were left: {steps:?}");
        assert!(!steps[..read].iter().any(has(108)), "waited {waited}: {steps:?}");
        e.consistent();
    }
}

/// A step as the executor got it: the slot, the first position and the rows of each segment, and
/// the time after which the model may pause it (0: it need not).
struct Ran {
    parts: Vec<(u32, u32, u32)>,
    pause_after: u32,
}

/// Reads a prompt of 700 rows whose turn has come, as 800 rows of others were read since it came,
/// on a model of `shape`. The engine is held in its step number `piece` from position `held` on:
/// `meanwhile` asks for more (it gets one of the texts read before, too), and then everything runs
/// to its end. Returns the steps, the index
/// of the held one and the long prompt's slot.
fn beside_a_long_prompt_whose_turn_has_come(
    shape: Shape,
    (held, piece): (u32, usize),
    meanwhile: impl FnOnce(&dyn Fn(&str) -> Handle, &mut Rng, &str) -> Vec<(Handle, String)>,
) -> (Vec<Ran>, usize, u32) {
    let mut rng = Rng(80);
    let (blocker, long) = (rng.prompt(61), rng.prompt(700));
    let before: Vec<String> = (0..8).map(|_| rng.prompt(100)).collect();
    let seen: Arc<Mutex<Vec<Ran>>> = Arc::default();
    let at: Arc<Mutex<Option<(usize, u32)>>> = Arc::default();
    let gate = Gate::new();
    let (observed, stopped, closer) = (seen.clone(), at.clone(), gate.clone());
    let model = model(Some(CHECKPOINT), shape);
    // Pieces of a pass, for the shape that pauses.
    let pieces = if model.config().pauses_wide_steps { 40 } else { 1 };
    let mut to_go = piece;
    let e = engine_with(&model, paused_config(), |host| {
        // Every step takes 2 ms by the executor's word, however busy the machine is.
        let host = host.with_pauses(16, pieces).with_delay(Duration::from_millis(2));
        host.with_gate(gate.clone()).with_observer(move |view| {
            let parts: Vec<(u32, u32, u32)> = (0..view.segments())
                .map(|i| view.segment(i))
                .map(|s| (s.slot, s.pos0 as u32, s.n_rows))
                .collect();
            let mut steps = observed.lock().unwrap();
            // Only the long prompt has positions from 200 on, or passes of more than 105 rows.
            let long = |s: &&(u32, u32, u32)| s.1 >= 200 || s.2 > 105;
            let mut at = stopped.lock().unwrap();
            if steps.is_empty() {
                closer.close();
            } else if let Some(s) = parts.iter().find(long)
                && s.1 >= held
                && at.is_none()
                && {
                    to_go -= 1;
                    to_go == 0
                }
            {
                *at = Some((steps.len(), s.0));
                closer.close();
            }
            steps.push(Ran { parts, pause_after: view.pause_after() });
        })
    });
    let ask = |text: &str| start(&e.rt, request(text, Some(1))).unwrap();
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = Instant::now() + LIMIT;
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_micros(200));
        }
    };
    let mut runs = vec![(ask(&blocker), blocker.clone())];
    wait("no step began", &|| !seen.lock().unwrap().is_empty());
    runs.push((ask(&long), long));
    let read = before[0].clone();
    runs.extend(before.into_iter().map(|text| (ask(&text), text)));
    gate.open();
    wait("the long prompt was not read", &|| at.lock().unwrap().is_some());
    runs.extend(meanwhile(&ask, &mut rng, &read));
    gate.open();
    for (run, text) in runs {
        assert_eq!(run.finish().text, fresh_run(shape, &text, 1).text);
    }
    e.consistent();
    let (at, slot) = at.lock().unwrap().unwrap();
    drop(e);
    let steps = std::mem::take(&mut *seen.lock().unwrap());
    (steps, at, slot)
}

/// A model whose steps are all alike, as a dense one's.
fn dense(c: &mut SyntheticConfig) {
    c.own_rows = 64;
    c.max_rows = 64;
    c.context_length = 1024;
}

/// A model that reads long prompts in passes that pause, as a mixture does.
fn mixture(c: &mut SyntheticConfig) {
    c.own_rows = 16;
    c.max_rows = 256;
    c.pauses_wide_steps = true;
    c.context_length = 1024;
}

/// A short request that comes while a long prompt is read whose turn had come is in the step
/// after the one that runs, on a dense model and beside a mixture's pass. Until 2026-12-25 a
/// dense model read all of the long one first: it had the turn, and only a pass pauses.
#[test]
fn a_short_request_is_in_the_next_step_beside_a_long_prompt_whose_turn_has_come() {
    for (name, shape) in [("dense", dense as Shape), ("mixture", mixture)] {
        let held = if name == "dense" { (200, 1) } else { (0, 1) };
        let (steps, at, slot) =
            beside_a_long_prompt_whose_turn_has_come(shape, held, |ask, rng, _| {
                let short = rng.prompt(12);
                vec![(ask(&short), short)]
            });
        let short = |s: &(u32, u32, u32)| s.0 != slot && s.1 == 0 && s.2 == 12;
        let read = steps[at..].iter().position(|step| step.parts.iter().any(short));
        assert_eq!(read, Some(1), "{name}: the steps after the one that ran");
        let left = steps[at + 1..].iter().filter(|step| step.parts.iter().any(|s| s.0 == slot));
        let left = left.count();
        assert!(left > 4, "{name}: {left} steps of the long prompt were left");
    }
}

/// Short requests without end beside a long prompt whose turn has come, on a dense model: the long
/// one goes on in every step with at least half of its rows, and so do the short ones.
#[test]
fn a_long_prompt_and_short_ones_without_end_share_every_step() {
    let (steps, at, slot) =
        beside_a_long_prompt_whose_turn_has_come(dense, (200, 1), |ask, rng, _| {
            let texts: Vec<String> = (0..60).map(|_| rng.prompt(40)).collect();
            texts.into_iter().map(|text| (ask(&text), text)).collect()
        });
    // The slot is another's once the long one, whose last part ends at 700, is read.
    let end = |step: &Ran| step.parts.iter().any(|s| s.0 == slot && s.1 + s.2 == 700);
    let last = steps.iter().position(end).unwrap();
    // From position 264 at the latest to 700 in halves of steps of 64, and a step more for each of
    // the two that end where a checkpoint is due (every 256 rows).
    assert!(last - at <= 500usize.div_ceil(32) + 2, "{} steps for the rest", last - at);
    let rows = |step: &Ran, own: bool| -> u32 {
        step.parts.iter().filter(|s| (s.0 == slot) == own).map(|s| s.2).sum()
    };
    for step in &steps[at + 1..last] {
        assert!(rows(step, true) > 0 && rows(step, false) >= 12, "{:?}", step.parts);
    }
}

/// Short requests without end beside the passes of a long prompt whose turn has come: a piece of
/// a pass and a step of theirs take turns to the end of the last pass. While one waits every pass
/// is bounded in time, though nobody generates. Until 2026-12-25 they went first until as many
/// rows as the pass has were read, and then waited for all that was left of it.
#[test]
fn a_long_prompts_passes_and_short_ones_without_end_take_turns() {
    let (steps, at, _) =
        beside_a_long_prompt_whose_turn_has_come(mixture, (0, 1), |ask, rng, _| {
            let texts: Vec<String> = (0..260).map(|_| rng.prompt(16)).collect();
            texts.into_iter().map(|text| (ask(&text), text)).collect()
        });
    let pass = |step: &Ran| step.parts.iter().any(|s| s.2 > 16);
    let last = steps.iter().rposition(pass).unwrap();
    assert!(last - at >= 200, "{} steps from the first piece of its passes", last - at);
    for pair in steps[at + 1..=last].windows(2) {
        assert_ne!(pass(&pair[0]), pass(&pair[1]), "{:?} {:?}", pair[0].parts, pair[1].parts);
    }
    for step in steps[at + 1..=last].iter().filter(|step| pass(step)) {
        assert!(step.pause_after > 0, "{:?} runs without a bound", step.parts);
    }
}

/// Short requests that come once a pass has run for some pieces have as much time as it has run,
/// before it goes on: here three of them, read in three steps. With one step for each piece of the
/// pass a request that is read in two steps, as replayed rows make it, waited for a piece between
/// them: 1.0 s to its first token on the 35B, and 0.2 without (2026-12-25).
#[test]
fn short_requests_beside_a_pass_have_the_time_it_has_run() {
    let (steps, at, _) =
        beside_a_long_prompt_whose_turn_has_come(mixture, (0, 4), |ask, rng, _| {
            let texts: Vec<String> = (0..3).map(|_| rng.prompt(15)).collect();
            texts.into_iter().map(|text| (ask(&text), text)).collect()
        });
    let pass = |step: &Ran| step.parts.iter().any(|s| s.2 > 16);
    let after: Vec<bool> = steps[at..at + 6].iter().map(pass).collect();
    assert_eq!(after, [true, false, false, false, true, true]);
}

/// A prompt that needs a pass of its own comes in the first pass of a long one whose turn had
/// come: it is read after that pass, also when it replays rows of the cache first, a pass of their
/// own. Until 2026-12-25 it waited for all passes of the long one.
#[test]
fn a_prompt_of_one_pass_goes_between_the_passes_of_a_long_one() {
    for replays in [false, true] {
        let (steps, at, slot) =
            beside_a_long_prompt_whose_turn_has_come(mixture, (0, 1), |ask, rng, read| {
                let text = rng.prompt(105);
                let cached = if replays { read.chars().take(40).collect() } else { String::new() };
                let own = text.chars().skip(cached.chars().count());
                let one: String = cached.chars().chain(own).collect();
                vec![(ask(&one), one)]
            });
        let parts = steps[at..].iter().flat_map(|step| &step.parts);
        let mut passes: Vec<(u32, u32, u32)> = parts.copied().filter(|s| s.2 > 16).collect();
        passes.dedup();
        let others: Vec<usize> = (0..passes.len()).filter(|&i| passes[i].0 != slot).collect();
        let expected: &[usize] = if replays { &[1, 2] } else { &[1] };
        assert_eq!(others, expected, "{passes:?}");
        assert!(passes.len() >= others.len() + 3, "{passes:?}");
    }
}
