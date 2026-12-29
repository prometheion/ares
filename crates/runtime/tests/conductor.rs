//! The conductor without a GPU: bookkeeping, planning, speculation, stopping
//! and event delivery, against an executor that computes picks on the host.
//!
//! These run in the default `cargo test`. What they prove is about the
//! conductor's decisions; that the kernels compute what the model should is
//! `tests/gpu.rs`'s business.

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ares_api::{Engine, EngineError, Event, EventSink, FinishReason, GenerateRequest, RequestId};
use ares_runtime::testing::{Failure, Fault, Faulty, Gate, HostExecutor};
use ares_runtime::{
    DrafterKind, FarPages, Model, Runtime, RuntimeConfig, Split, SyntheticConfig, SyntheticModel,
};
use common::*;

fn model(configure: impl FnOnce(&mut SyntheticConfig)) -> Arc<SyntheticModel> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 512;
    configure(&mut config);
    Arc::new(SyntheticModel::new(config).unwrap())
}

fn config(speculation: bool, pages: u32) -> RuntimeConfig {
    RuntimeConfig {
        pages,
        cells_per_page: 16,
        max_slots: 64,
        // A window of one row is no drafts at all.
        window_rows: if speculation { 8 } else { 1 },
        warm_up: false,
        ..RuntimeConfig::default()
    }
}

fn runtime_with(
    model: &Arc<SyntheticModel>,
    config: RuntimeConfig,
    executor: impl FnOnce(HostExecutor) -> HostExecutor,
) -> Runtime {
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots);
    Runtime::start(model.clone(), Box::new(executor(host)), config).unwrap()
}

fn runtime(model: &Arc<SyntheticModel>, speculation: bool) -> Runtime {
    runtime_with(model, config(speculation, 4096), |e| e)
}

/// A context as large as the pool. A request with no limit of its own then
/// generates for seconds of steps and not for a tenth of one, so a test that
/// cancels it, shuts it down or sends something next to it finds it running
/// however late the test's thread gets to it.
fn roomy(c: &mut SyntheticConfig) {
    c.context_length = 65_536;
}

/// A model whose text loops and changes its loop every 40 positions, and whose
/// MTP block gets the first links right more often than the last.
fn repeating(c: &mut SyntheticConfig) {
    c.context.window = 1;
    c.context.epoch = 40;
    c.context.buckets = 512;
    c.mtp_links = 7;
    c.mtp_accuracy = vec![0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4];
}

/// Gives the model an MTP block with these chances for its links.
fn drafter(c: &mut SyntheticConfig, accuracy: &[f64]) {
    c.context.window = 1;
    c.mtp_links = 7;
    c.mtp_accuracy = accuracy.to_vec();
}

/// A model whose text never repeats inside a request (its next token depends
/// on the position, which changes at every token) and whose MTP block is
/// never right: only text another request wrote can be drafted.
fn never_repeating(c: &mut SyntheticConfig) {
    drafter(c, &[0.0]);
    c.context.epoch = 1;
    c.context.buckets = 512;
}

#[test]
fn a_request_says_the_same_alone_and_next_to_others_with_and_without_speculation() {
    for repetitive in [false, true] {
        for speculation in [false, true] {
            let model = model(|c| {
                if repetitive {
                    repeating(c)
                }
            });
            // A little delay per step lets requests arrive between steps.
            let rt = runtime_with(&model, config(speculation, 4096), |e| {
                e.with_delay(Duration::from_micros(300))
            });
            output_is_independent_of_the_batch(&rt, Duration::from_micros(400));
        }
    }
}

#[test]
fn speculation_changes_the_number_of_steps_and_not_the_text() {
    let model = model(repeating);
    // A step costs a fixed time whatever its rows, as reading the weights does,
    // so a verified draft is nearly free and the planner asks for them.
    let slow = |speculation| {
        runtime_with(&model, config(speculation, 4096), |e| {
            e.with_delay(Duration::from_micros(200))
        })
    };
    let (plain, drafted) = (slow(false), slow(true));
    let expected = outputs_of(&plain, 99, 12);
    let zero = snapshot(&slow(false));
    let before = snapshot(&drafted);
    let got = outputs_of(&drafted, 99, 12);
    assert_eq!(got, expected, "speculation must not change what is said");

    let plain = since(&snapshot(&plain), &zero);
    let drafted = since(&snapshot(&drafted), &before);
    assert_eq!(plain["draft_rows"], 0, "no drafts without speculation");
    assert!(drafted["accepted"] > 100, "text that repeats gets drafts accepted: {drafted:?}");
    assert!(
        drafted["rejected"] > 0,
        "the loop changes every 40 positions, so some drafts are wrong: {drafted:?}"
    );
    assert!(
        // Only the stretches of a loop after it has closed can be drafted, so
        // this is far from half.
        drafted["steps"] * 100 < plain["steps"] * 85,
        "accepted drafts save steps: {} steps against {}",
        drafted["steps"],
        plain["steps"]
    );
    assert_eq!(plain["tokens"], drafted["tokens"]);
}

#[test]
fn rows_the_model_leaves_without_an_expert_give_no_draft_and_change_no_text() {
    // A model whose rows that verify drafts never wait for the file: some of
    // them are left without an expert and pick something else, and say so.
    let model = model(repeating);
    let plain = runtime(&model, false);
    let expected = outputs_of(&plain, 41, 6);
    let leaving = runtime_with(&model, config(true, 4096), |e| {
        e.with_delay(Duration::from_micros(200))
            .leaving(|step, row| (step + u64::from(row)) % 3 == 0)
    });
    let before = snapshot(&leaving);
    assert_eq!(outputs_of(&leaving, 41, 6), expected, "a left row changed the text");
    let c = snapshot(&leaving).counters;
    assert!(c.windows_left - before.counters.windows_left > 20, "{c:?}");
    assert!(c.drafts_accepted - before.counters.drafts_accepted > 50, "{c:?}");
}

#[test]
fn a_round_says_what_its_draft_rows_are_worth() {
    // The record of every round with windows says what each draft row is
    // worth: what a token costs times the chance that the drafts up to the
    // row's own are right, so less from row to row, and nothing for a first
    // row, which is certain.
    let model = model(repeating);
    let seen = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
    let watch = seen.clone();
    // An engine that measured nothing at its start has no price for its first
    // round, so that one says nothing.
    let mut priced = false;
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.with_delay(Duration::from_micros(200)).with_observer(move |record| {
            if record.drafts_only() {
                return;
            }
            for i in 0..record.segments() {
                let s = record.segment(i);
                if s.direct {
                    continue;
                }
                if !std::mem::replace(&mut priced, true) && record.row_worth(s.row0).is_none() {
                    continue;
                }
                let worth: Vec<f32> = (s.row0..s.row0 + s.n_rows)
                    .map(|row| record.row_worth(row).expect("a round with windows says it"))
                    .collect();
                watch.lock().unwrap().push(worth);
            }
        })
    });
    alone(&rt, "a text that loops", Some(200));
    let windows = seen.lock().unwrap();
    assert!(windows.len() > 10, "{windows:?}");
    for w in windows.iter() {
        assert_eq!(w[0], 0.0, "{w:?}");
        assert!(w[1..].windows(2).all(|p| 0.0 <= p[1] && p[1] <= p[0]), "{w:?}");
    }
    assert!(windows.iter().any(|w| w[1] > 0.0), "{windows:?}");
}

#[test]
fn a_drafter_that_is_measured_makes_so_many_drafts_for_every_window_and_nothing_else_drafts() {
    // Drafts that are dear and mostly wrong, which no round would take, and a text that was
    // written before, which the n-gram drafter would copy.
    let model = model(|c| drafter(c, &[0.4, 0.3, 0.5]));
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(100)));
    let expected = alone(&rt, "a text", Some(200));
    let lengths = || snapshot(&rt).counters.draft_lengths;
    let more = |before: &[[u64; ares_runtime::DRAFT_POSITIONS + 1]], source: usize| {
        let now = lengths();
        now[source].iter().zip(before[source]).map(|(a, b)| a - b).collect::<Vec<_>>()
    };
    for links in [3usize, 1] {
        rt.measure_drafts(Some((DrafterKind::Mtp, links as u32)));
        let before = lengths();
        assert_eq!(alone(&rt, "a text", Some(200)), expected);
        assert_eq!(more(&before, 0).iter().sum::<u64>(), 0, "the n-gram drafter drafts nothing");
        let mtp = more(&before, 1);
        // Only the last windows, of which fewer tokens are wanted, carry fewer.
        let (as_asked, all) = (mtp[links], mtp.iter().sum::<u64>());
        assert!(as_asked > 50 && all - as_asked <= links as u64, "{links}: {mtp:?}");
    }
    let c = snapshot(&rt).counters;
    let accepted =
        |at: usize| c.drafts_accepted_at[1][at] as f64 / c.drafts_tested_at[1][at].max(1) as f64;
    assert!((0.25..0.55).contains(&accepted(0)), "{c:?}");
    // It ends, and the drafts are chosen by what pays again.
    rt.measure_drafts(None);
    let before = lengths();
    assert_eq!(alone(&rt, "a text", Some(200)), expected);
    assert!(more(&before, 0).iter().sum::<u64>() > 0);
    // A drafter the model does not have.
    rt.measure_drafts(Some((DrafterKind::Dflash, 3)));
    assert_eq!(alone(&rt, "a text", Some(200)), expected);
}

/// While the model says its drafters cannot draft (an MTP block whose experts are lent to a
/// prompt read alone), the conductor asks them for nothing, even a drafter that is measured,
/// and asks again once they are back.
#[test]
fn a_model_whose_drafters_are_paused_is_asked_for_no_drafts_of_them() {
    let model = model(|c| drafter(c, &[0.9]));
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(100)));
    let mtp_windows = || snapshot(&rt).counters.draft_lengths[1].iter().sum::<u64>();
    rt.measure_drafts(Some((DrafterKind::Mtp, 3)));
    let paused = &model.config().mtp_paused;
    paused.store(true, std::sync::atomic::Ordering::Release);
    let before = mtp_windows();
    let expected = alone(&rt, "a text", Some(100));
    assert_eq!(mtp_windows(), before, "no window drafted with the paused drafter");
    paused.store(false, std::sync::atomic::Ordering::Release);
    assert_eq!(alone(&rt, "a text", Some(100)), expected);
    assert!(mtp_windows() > before + 20, "the drafter drafts again");
}

/// What the last step left in borrowed memory for the start of the next record (the rows of a
/// prompt that the MTP block follows) is read before the engine idles and the model gives the
/// memory back (#570): a prompt whose request ends with its step is followed by a record
/// without rows, not by the next request's, which would find other bytes there.
#[test]
fn what_the_next_record_reads_is_read_before_the_model_gives_its_memory_back() {
    let model = model(|c| {
        c.own_rows = 8;
        c.max_rows = 128;
    });
    let due = model.config().follow_due.clone();
    let records = Arc::new(Mutex::new(Vec::<(u32, Option<bool>)>::new()));
    let (seen, mut owed) = (records.clone(), false);
    let rt = runtime_with(&model, config(false, 4096), |e| {
        e.with_observer(move |record| {
            // Whether the rows of a step on borrowed memory are still there for this record.
            let there = due.swap(record.rows() > 8, Ordering::AcqRel);
            let owes = std::mem::replace(&mut owed, record.rows() > 8);
            seen.lock().unwrap().push((record.rows(), owes.then_some(there)));
        })
    });
    let long = "a prompt longer than the rows the model keeps memory for";
    for _ in 0..3 {
        start(&rt, request(long, Some(1))).unwrap().finish();
        // The engine idles, and then a short request comes.
        std::thread::sleep(Duration::from_millis(20));
        start(&rt, request("short", Some(2))).unwrap().finish();
    }
    rt.shutdown();
    let records = records.lock().unwrap();
    let wide = records.iter().filter(|(rows, _)| *rows > 8).count();
    let read: Vec<_> =
        records.iter().filter_map(|(rows, there)| Some((*rows, (*there)?))).collect();
    assert_eq!(wide, 3, "{records:?}");
    assert_eq!(read, [(0, true); 3], "{records:?}");
}

#[test]
fn text_that_does_not_repeat_gets_few_drafts_accepted() {
    let model = model(never_repeating);
    let rt = runtime(&model, true);
    let before = snapshot(&rt);
    outputs_of(&rt, 5, 8);
    let after = snapshot(&rt);
    let (a, b) = (&after.counters, &before.counters);
    // The MTP draft is a guess among 256 tokens and never right: the
    // planner learns to stop asking for it after a few windows. (The steps
    // are timed by the conductor's clock here, so how few depends on how busy
    // the machine is. What the n-gram drafter finds depends on it too: the requests
    // run side by side, and their texts meet where two of them reach the same
    // token at the same position.)
    let mtp_windows: u64 =
        a.draft_lengths[1].iter().sum::<u64>() - b.draft_lengths[1].iter().sum::<u64>();
    let mtp_accepted: u64 =
        a.drafts_accepted_at[1].iter().sum::<u64>() - b.drafts_accepted_at[1].iter().sum::<u64>();
    let windows = a.window_rows - b.window_rows;
    assert_eq!(mtp_accepted, 0, "{a:?}");
    assert!(mtp_windows * 20 <= windows, "{mtp_windows} of {windows} windows: {a:?}");
}

#[test]
fn a_text_another_request_wrote_is_drafted_from_the_corpus_all_requests_share() {
    // A draft can only come from what another request read and wrote.
    let model = model(never_repeating);
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(200)));
    let first = alone(&rt, "written twice", Some(200));
    let before = snapshot(&rt);
    assert!(before.counters.steps >= 190, "the first request found nothing to copy");
    let second = alone(&rt, "written twice", Some(200));
    assert_eq!(second, first);
    let d = since(&snapshot(&rt), &before);
    assert!(d["accepted"] > 150, "the second request copies the first: {d:?}");
    assert!(d["steps"] < 80, "{d:?}");
    assert_eq!(d["rejected"], 0, "{d:?}");
}

#[test]
fn cancelling_frees_the_pages_at_once() {
    let model = model(roomy);
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(500)));
    cancel_frees_pages_and_spares_the_others(&rt);
}

#[test]
fn more_requests_than_the_pool_holds_wait_in_line_and_say_the_same() {
    // 32 pages of 16 cells. A request of 40 prompt tokens and 100 of output
    // is charged 3 pages and 7: three of them fit next to each other.
    let model = model(|c| c.context_length = 256);
    for speculation in [false, true] {
        let rt = runtime_with(&model, config(speculation, 32), |e| {
            e.with_delay(Duration::from_micros(300))
        });
        more_requests_than_fit_wait_and_say_the_same(&rt, 3);
    }
}

#[test]
fn more_requests_than_the_devices_have_slots_for_wait_in_line() {
    // Pages for everybody, slots for four.
    let model = model(|_| {});
    let config = RuntimeConfig { max_slots: 4, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| e.with_delay(Duration::from_micros(300)));
    more_requests_than_fit_wait_and_say_the_same(&rt, 4);
}

#[test]
fn a_request_that_writes_more_than_expected_gives_way_and_comes_back() {
    // 24 pages of 16 cells; a request of 26 prompt tokens and 180 of output
    // ends with 13 pages. The accounting is told to expect a twentieth of
    // the output, so it lets four in where two fit.
    for repetitive in [false, true] {
        let model = model(|c| {
            c.context_length = 256;
            if repetitive {
                repeating(c)
            }
        });
        let config = RuntimeConfig { output_ratio: 0.05, ..config(true, 24) };
        let rt = runtime_with(&model, config, |e| e.with_delay(Duration::from_micros(100)));
        a_request_that_gives_way_comes_back_and_says_the_same(&rt);
    }
}

#[test]
fn a_request_alone_runs_to_the_end_of_the_pool_and_its_drafts_are_cut_there() {
    // A model whose text falls into a loop and stays there, so that drafts
    // are proposed up to the last cell.
    let model = model(|c| {
        drafter(c, &[0.9, 0.8, 0.7]);
        c.context.epoch = 0;
        c.context.buckets = 512;
    });
    // Prompts of several lengths, so that the windows of some of them reach
    // past the pool's last cell.
    let prompts: Vec<String> =
        (0..6).map(|n| format!("alone in a small pool{}", ".".repeat(n))).collect();
    let run = |speculation| {
        // 6 pages of 16 cells in a context of 512.
        let rt = runtime_with(&model, config(speculation, 6), |e| {
            e.with_delay(Duration::from_micros(200))
        });
        let runs: Vec<Run> = prompts
            .iter()
            .map(|prompt| the_last_request_runs_to_the_end_of_the_pool(&rt, prompt, 96))
            .collect();
        (runs, snapshot(&rt).counters)
    };
    let ((plain, plain_counters), (drafted, counters)) = (run(false), run(true));
    assert_eq!(drafted, plain, "the text is the same to the last cell");
    assert_eq!(plain_counters.draft_rows_cut, 0);
    assert!(counters.drafts_accepted > 0, "{counters:?}");
    // Drafts that reach past the pool are dropped, and the request goes on
    // a row at a time to the pool's end.
    assert!(counters.draft_rows_cut > 0, "{counters:?}");
}

#[test]
fn a_request_in_line_can_be_cancelled_and_the_others_go_on() {
    let model = model(|c| c.context_length = 256);
    let gate = Gate::new();
    // Two slots: the third and fourth request wait.
    let config = RuntimeConfig { max_slots: 2, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| e.with_gate(gate.clone()));
    let expected = alone(&rt, "in line 3", Some(20));
    gate.close();
    let handles: Vec<Handle> =
        (0..4).map(|i| start(&rt, request(&format!("in line {i}"), Some(20))).unwrap()).collect();
    let mut handles = handles.into_iter();
    let (first, second) = (handles.next().unwrap(), handles.next().unwrap());
    let (third, fourth) = (handles.next().unwrap(), handles.next().unwrap());
    rt.cancel(third.id);
    gate.open();
    let cancelled = third.finish();
    assert_eq!(cancelled.finish, FinishReason::Cancelled);
    assert_eq!(cancelled.usage.completion_tokens, 0, "it never ran");
    assert_eq!(cancelled.text, "");
    for handle in [first, second] {
        assert_eq!(handle.finish().usage.completion_tokens, 20);
    }
    assert_eq!(fourth.finish(), expected);
    let s = snapshot(&rt);
    assert_eq!((s.active, s.waiting), (0, 0));
    assert_eq!(s.pages_free, s.pages_capacity);
}

/// A prompt that is longer than the ones that keep coming starts after a bounded number of
/// them (#530; it had not started after 1500).
#[test]
fn a_longer_prompt_does_not_wait_for_ever_behind_shorter_ones() {
    for slots in [1, 4] {
        let model = model(|_| {});
        let config = RuntimeConfig { max_slots: slots, ..config(false, 4096) };
        let rt = runtime_with(&model, config, |e| e);
        let mut short = (0..).map(|i| {
            start(&rt, request(&format!("a short prompt, number {i:06}"), Some(2))).unwrap()
        });
        // Always more of them in line than there are places.
        let mut line: std::collections::VecDeque<Handle> = short.by_ref().take(16).collect();
        let ended = Arc::new(AtomicBool::new(false));
        let seen = ended.clone();
        let long = start_seen(&rt, request(&"longer ".repeat(6), Some(2)), move |event| {
            if matches!(event, Event::Done { .. }) {
                seen.store(true, Ordering::Release);
            }
        })
        .unwrap();
        let mut others = 0;
        while !ended.load(Ordering::Acquire) {
            assert!(others < 200, "{slots} places: it waits behind {others} others");
            line.pop_front().expect("others wait").finish();
            line.extend(short.next());
            others += 1;
        }
        assert_eq!(long.finish().usage.completion_tokens, 2);
        line.into_iter().for_each(|other| drop(other.finish()));
    }
}

#[test]
fn a_prompt_the_pool_cannot_hold_is_the_one_refusal() {
    // 4 pages of 16 cells in a context of 512: a prompt of 64 tokens leaves
    // no cell for the first token after it.
    let model = model(|_| {});
    let rt = runtime_with(&model, config(true, 4), |e| e);
    let long = "y".repeat(64);
    assert_eq!(
        start(&rt, request(&long, Some(1))).unwrap_err(),
        EngineError::ContextOverflow { prompt_tokens: 64, limit: 64 }
    );
    let fits = "y".repeat(63);
    let run = run_one(&rt, request(&fits, None));
    assert_eq!((run.finish, run.usage.completion_tokens), (FinishReason::Length, 2));
}

/// The bound of one request (`--max-request-context`, #286) is below the model's context and the
/// pool: a prompt that reaches it is refused naming it, a reply that reaches it ends with
/// `length`, and the smaller of it and the request's own `max_tokens` ends the reply.
#[test]
fn a_request_holds_at_most_the_bound_of_the_server() {
    let model = model(roomy);
    let bounded = RuntimeConfig { max_request_context: Some(32), ..config(true, 4096) };
    let rt = runtime_with(&model, bounded, |e| e);
    assert_eq!(
        start(&rt, request(&"y".repeat(32), Some(1))).unwrap_err(),
        EngineError::ContextOverflow { prompt_tokens: 32, limit: 32 }
    );
    let run = run_one(&rt, request(&"y".repeat(20), None));
    assert_eq!(run.finish, FinishReason::Length);
    assert_eq!((run.usage.prompt_tokens, run.usage.completion_tokens), (20, 12));
    // #287: the usage tells the bound the request ran under and what it had left.
    assert_eq!((run.usage.context_limit, run.usage.context_remaining), (32, 0));
    let run = run_one(&rt, request(&"y".repeat(20), Some(5)));
    assert_eq!((run.finish, run.usage.completion_tokens), (FinishReason::Length, 5));
    assert_eq!((run.usage.context_limit, run.usage.context_remaining), (32, 7));
    // Beside a request that holds its whole bound a second one starts and runs.
    let first = start(&rt, request(&"y".repeat(20), None)).unwrap();
    let second = start(&rt, request(&"z".repeat(20), None)).unwrap();
    for handle in [first, second] {
        let run = handle.finish();
        assert_eq!((run.usage.prompt_tokens, run.usage.completion_tokens), (20, 12));
    }
    // Without the bound the same prompt runs on to the model's context.
    let rt = runtime_with(&model, config(true, 4096), |e| e);
    let run = run_one(&rt, request(&"y".repeat(20), Some(100)));
    assert_eq!(run.usage.completion_tokens, 100);
    // The model's context and the pool bound it: 4096 pages of 16 cells.
    assert_eq!((run.usage.context_limit, run.usage.context_remaining), (65_536, 65_536 - 120));
}

#[test]
fn shutdown_ends_requests_in_flight_and_joins_the_conductor() {
    let model = model(|c| c.context_length = 4096);
    let gate = Gate::new();
    let rt = runtime_with(&model, config(true, 64 * 256), |e| {
        e.with_gate(gate.clone()).with_delay(Duration::from_millis(1))
    });
    shutdown_ends_everything(&rt);
}

#[test]
fn shutting_down_while_a_step_is_held_waits_for_it_and_then_ends_everything() {
    let model = model(roomy);
    let gate = Gate::new();
    // A little delay per step, so that the request is still running when
    // the gate closes.
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.with_gate(gate.clone()).with_delay(Duration::from_micros(200))
    });
    let handle = start(&rt, request("held", None)).unwrap();
    handle.wait_for_text(1);
    gate.close();
    // The conductor is inside a step; the shutdown queues behind it.
    let opener = {
        let gate = gate.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            gate.open();
        })
    };
    rt.shutdown();
    opener.join().unwrap();
    assert_eq!(handle.finish().finish, FinishReason::Cancelled);
    assert!(!rt.is_running());
}

#[test]
fn dropping_the_runtime_ends_requests_too() {
    let model = model(roomy);
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_millis(1)));
    let handle = start(&rt, request("dropped", None)).unwrap();
    handle.wait_for_text(1);
    drop(rt);
    assert_eq!(handle.finish().finish, FinishReason::Cancelled);
}

#[test]
fn bad_requests_are_refused_before_anything_starts() {
    let model = model(|_| {});
    bad_requests_are_refused_at_once(&runtime(&model, true), 512);
}

#[test]
fn requests_end_with_the_right_reason_and_counts() {
    for (speculation, repetitive) in [(false, false), (true, false), (true, true)] {
        let model = model(|c| {
            if repetitive {
                repeating(c)
            }
        });
        requests_end_for_the_right_reason(&runtime(&model, speculation), 512);
    }
}

#[test]
fn an_end_token_ends_requests_at_its_first_occurrence_with_and_without_speculation() {
    for speculation in [false, true] {
        the_end_token_ends_a_request_where_it_first_comes_up(&|eos| {
            let model = model(|c| {
                repeating(c);
                c.eos = eos;
            });
            runtime(&model, speculation)
        });
    }
}

#[test]
fn a_sink_that_refuses_cancels_the_request_and_frees_its_pages() {
    let model = model(|_| {});
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(200)));
    let total = snapshot(&rt).pages_capacity;
    let delivered = Arc::new(AtomicUsize::new(0));
    let count = delivered.clone();
    let sink = EventSink::new(move |_| count.fetch_add(1, Ordering::SeqCst) < 3);
    let mut r = request("slow client", None);
    r.id = RequestId(900_001);
    rt.submit(r, sink).unwrap();
    let deadline = std::time::Instant::now() + LIMIT;
    while snapshot(&rt).counters.requests_cancelled == 0 {
        assert!(std::time::Instant::now() < deadline, "the request was never cancelled");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(snapshot(&rt).pages_free, total);
    assert_eq!(
        delivered.load(Ordering::SeqCst),
        4,
        "three accepted, then the refusal; nothing after"
    );
    assert_eq!(snapshot(&rt).counters.requests_cancelled, 1);
}

#[test]
fn an_id_in_use_is_refused_by_a_terminal_event() {
    let model = model(roomy);
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_millis(1)));
    let first = request("first", None);
    let id = first.id;
    let first = start(&rt, first).unwrap();
    first.wait_for_text(1);
    let mut second = request("second", Some(3));
    second.id = id;
    let error = start(&rt, second).unwrap().failure();
    assert!(matches!(error, EngineError::InvalidRequest(m) if m.contains("in use")));
    rt.cancel(id);
    assert_eq!(first.finish().finish, FinishReason::Cancelled);
}

#[test]
fn long_prompts_are_read_in_chunks_next_to_generation_and_say_the_same() {
    let mut rng = Rng(42);
    let long = rng.prompt(300);
    // The request that generates has no limit and outlasts the test.
    let model = model(|c| {
        roomy(c);
        c.max_rows = 64;
    });

    // Reference: the long prompt in few big steps, alone.
    let wide = runtime_with(&model, RuntimeConfig { max_rows: 0, ..config(false, 4096) }, |e| e);
    let reference = alone(&wide, &long, Some(30));
    drop(wide);

    // A generating request is running when the long prompt arrives, and the
    // steps are small: the prompt must go through next to generation.
    let rt = runtime_with(&model, RuntimeConfig { max_rows: 16, ..config(false, 4096) }, |e| {
        e.with_delay(Duration::from_micros(300))
    });
    let generating = start(&rt, request("already generating", None)).unwrap();
    generating.wait_for_text(5);
    let before = snapshot(&rt);
    let run = run_one(&rt, request(&long, Some(30)));
    assert_eq!(run, reference, "chunking the prompt must not change the answer");
    let d = since(&snapshot(&rt), &before);
    assert!(d["mixed"] >= 3, "the prompt shared steps with the generating request: {d:?}");
    assert!(d["steps"] >= 300 / 16, "{d:?}");
    rt.cancel(generating.id);
    assert_eq!(generating.finish().finish, FinishReason::Cancelled, "it generated all the while");
}

#[test]
fn the_page_tables_the_devices_hold_match_the_conductors() {
    let model = model(repeating);
    let host = HostExecutor::new(model.clone(), 64, 64).with_delay(Duration::from_micros(300));
    let tables = host.tables();
    let rt = Runtime::start(model.clone(), Box::new(host), config(true, 4096)).unwrap();
    let handles: Vec<Handle> = (0..6)
        .map(|i| {
            start(&rt, request(&format!("table check {i} with a prompt of some length"), Some(200)))
                .unwrap()
        })
        .collect();
    // Look at the tables several times while the sequences grow, are
    // cut by rejected drafts and grow again.
    let mut checked = 0;
    while checked < 20 {
        let sequences = rt.sequences().unwrap();
        // The question is answered between steps, so the devices have been
        // told everything the conductor holds.
        let mirror = tables.lock().unwrap();
        for s in &sequences {
            assert_eq!(&mirror[s.slot as usize][..s.pages.len()], &s.pages[..], "{s:?}");
            assert_eq!(s.pages.len() as u64, s.cells.div_ceil(16));
        }
        checked += 1;
        drop(mirror);
        std::thread::sleep(Duration::from_millis(2));
    }
    for handle in handles {
        handle.finish();
    }
}

#[test]
fn a_failing_device_ends_every_request_with_an_error_and_stops_taking_new_ones() {
    let model = model(|_| {});
    let rt = runtime_with(&model, config(true, 4096), |e| e.failing_at(5));
    assert_eq!(rt.failure(), None, "an engine that works has no failure to tell");
    let handles: Vec<Handle> =
        (0..4).map(|i| start(&rt, request(&format!("doomed {i}"), None)).unwrap()).collect();
    for handle in handles {
        let error = handle.failure();
        assert!(matches!(&error, EngineError::Internal(m) if m.contains("injected")), "{error}");
    }
    let later = start(&rt, request("after", Some(1))).unwrap().failure();
    assert!(matches!(later, EngineError::Internal(_)), "{later}");
    // Whoever holds the engine can ask, without a request, why it serves none.
    let said = rt.failure().expect("the engine says that it failed");
    assert!(said.contains("injected"), "{said}");
}

/// The token whose sequences a check finds wrong ([`HostExecutor::faulting_on`]): the byte of
/// `\u{1}`, which no prompt of these tests holds but the one that is to fail.
const POISON: u32 = 1;

/// A check that finds one sequence's state wrong in a step ends that request alone, with an
/// error: the others answer as alone, the engine takes the next request, and the counters
/// say why it ended (#291). `after` is the step of the sequence the check fails in: 0 is
/// its first, a prompt's; later ones are windows of its reply, with drafts.
fn one_fault_ends_one_request(after: u32) {
    let model = model(repeating);
    let reference = runtime(&model, true);
    // Steps that cost something, so that the model's drafter is measured and its chains run
    // in steps of their own, which a fault may come in too.
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.faulting_on(POISON, after).with_delay(Duration::from_micros(200))
    });
    let prompts: Vec<String> =
        (0..5).map(|i| format!("the sequence of request {i} is fine")).collect();
    let expected: Vec<Run> = prompts.iter().map(|p| alone(&reference, p, Some(40))).collect();
    let before = snapshot(&rt);
    let mut handles: Vec<Handle> =
        prompts.iter().map(|p| start(&rt, request(p, Some(40))).unwrap()).collect();
    let doomed = start(&rt, request("this one is \u{1} wrong", Some(40))).unwrap();
    handles.extend(prompts.iter().take(2).map(|p| start(&rt, request(p, Some(40))).unwrap()));
    let error = doomed.failure();
    assert!(
        matches!(&error, EngineError::Internal(m) if m.contains("hold token 1")
            && m.contains("the engine goes on")),
        "{error}"
    );
    for (i, handle) in handles.into_iter().enumerate() {
        let run = handle.finish();
        assert_eq!(run.text, expected[i % 5].text, "request {i} beside the one that failed");
    }
    // The engine goes on: it answers the next request as before, and has no failure to tell.
    assert_eq!(alone(&rt, &prompts[0], Some(40)).text, expected[0].text);
    assert_eq!(rt.failure(), None);
    let (now, before) = (snapshot(&rt).counters, before.counters);
    assert_eq!(now.requests_faulted - before.requests_faulted, 1);
    assert_eq!(now.requests_cancelled - before.requests_cancelled, 1);
    assert_eq!(now.faults_passed_over, 0);
}

/// A request that finds no room in the RAM limit for its checkpoint ends with the lack of
/// memory named (a 507 for the client, #305), counted as such, and the engine serves on.
#[test]
fn a_request_without_room_for_its_checkpoint_ends_with_no_memory_and_the_engine_serves_on() {
    let model = model(repeating);
    let reference = runtime(&model, true);
    let fine = "the sequence of the next request is fine";
    let expected = alone(&reference, fine, Some(40)).text;
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.faulting_for_memory_on(POISON, 0).with_delay(Duration::from_micros(200))
    });
    let doomed = start(&rt, request("this one is \u{1} wrong", Some(40))).unwrap();
    let error = doomed.failure();
    assert!(
        matches!(&error, EngineError::NoMemory(m) if m.contains("hold token 1")
            && m.contains("the engine goes on")),
        "{error}"
    );
    assert_eq!(alone(&rt, fine, Some(40)).text, expected);
    assert_eq!(rt.failure(), None);
    let counters = snapshot(&rt).counters;
    assert_eq!((counters.requests_no_memory, counters.requests_faulted), (1, 0));
}

/// A request whose K and V beyond VRAM find the RAM limit short while the elastic users hold all
/// their allowances leave, and the prompt cache nothing it can give now, goes on: the model is
/// asked past the allowances (the tier of experts gives what the K and V lack, down to its
/// floor) before a request ends. Until 2026-12-15 the conductor ended it with 507 at once, as a
/// request of 338K tokens on the 35B ended for 1.1 MiB beside a tier of 14.4 GiB above a floor
/// of 48.6 MiB (#258).
#[test]
fn k_and_v_beyond_vram_take_the_tier_past_its_allowance_before_a_request_ends() {
    let far =
        |c: &mut SyntheticConfig| c.far_pages = Some(FarPages { first: 2, page_bytes: 1 << 20 });
    let model = model(far);
    // Pages of 16 cells: the prompt reaches page 4, beyond VRAM from page 2 on.
    let prompt = "a prompt whose pages reach beyond the two that the devices hold, page by page";
    let expected = alone(&runtime(&model, false), prompt, Some(20)).text;
    let fault = Fault { device: 0, step: 0, how: Failure::FarRoom { short: 1 << 20 } };
    let tight = Arc::new(Faulty::new(SyntheticModel::new(model.config().clone()).unwrap(), fault));
    let config = config(false, 4096);
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots);
    let rt = Runtime::start(tight.clone(), Box::new(host), config).unwrap();
    let run = alone(&rt, prompt, Some(20));
    assert!(tight.given_past(), "the model was not asked past its allowances");
    assert_eq!(run.text, expected);
    assert_eq!(snapshot(&rt).counters.requests_no_memory, 0);
    assert_eq!(rt.failure(), None);
}

/// A monitor that asks for the statistics while a long step runs gets those the conductor kept
/// as the step began, in a fraction of the step, and not the answer after it (#311).
#[test]
fn the_statistics_are_answered_while_a_long_prompt_step_runs() {
    let model = model(repeating);
    let rt =
        runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_millis(1500)));
    let handle = start(&rt, request("the prompt of a step that takes a while", Some(2))).unwrap();
    // The step of the prompt runs now.
    std::thread::sleep(Duration::from_millis(300));
    let asked = Instant::now();
    let snapshot = rt.snapshot_quick().expect("the statistics come while the step runs");
    let took = asked.elapsed();
    assert!(took < Duration::from_millis(1000), "answered after {took:?}");
    assert_eq!(snapshot.active, 1, "the request that runs is counted");
    handle.finish();
    // Between steps the conductor itself answers, with the steps run since.
    let after = rt.snapshot_quick().expect("answered");
    assert!(after.counters.steps >= snapshot.counters.steps);
}

/// A monitor never reads a counter that falls: a decode step that outlasts the monitor's wait is
/// answered from a copy kept while it runs, and that copy is no older than the last answer the
/// conductor gave between steps (#311). The steps of a reply cost 600 ms, a prompt's almost
/// nothing, so a scrape lands in the middle of a decode step again and again.
#[test]
fn the_statistics_a_monitor_reads_during_decode_steps_never_go_back() {
    let model = model(repeating);
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.with_step_cost(|rows| {
            if rows > 2 { Duration::from_millis(1) } else { Duration::from_millis(600) }
        })
    });
    let handle =
        start(&rt, request("the prompt of a request whose reply takes long steps", Some(4)))
            .unwrap();
    let mut seen = 0;
    let began = Instant::now();
    while began.elapsed() < Duration::from_millis(2600) {
        let steps = rt.snapshot_quick().expect("answered").counters.steps;
        assert!(steps >= seen, "the steps fell from {seen} to {steps}");
        seen = steps;
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(seen >= 1, "the request's steps ran meanwhile: {seen}");
    handle.finish();
}

#[test]
fn a_fault_of_one_sequence_in_its_prompt_ends_that_request_alone() {
    one_fault_ends_one_request(0);
}

#[test]
fn a_fault_of_one_sequence_in_its_reply_ends_that_request_alone() {
    // The third step of the reply is a window without drafts, the sixth one with them, whose
    // rows the next record commits all the same.
    for after in [3, 6, 9, 12, 20] {
        one_fault_ends_one_request(after);
    }
}

/// A request that runs alone and is found wrong in any step of its reply, those that only
/// draft among them: a step that only drafts may then lose its only part, and the engine
/// still answers the next request.
#[test]
fn a_fault_of_the_only_sequence_leaves_the_engine_serving() {
    let model = model(repeating);
    let reference = runtime(&model, true);
    let fine = "the sequence of the next request is fine";
    let expected = alone(&reference, fine, Some(40)).text;
    for after in 0..12 {
        let rt = runtime_with(&model, config(true, 4096), |e| {
            e.faulting_on(POISON, after).with_delay(Duration::from_micros(200))
        });
        let doomed = start(&rt, request("this one is \u{1} wrong", Some(40))).unwrap();
        let error = doomed.failure();
        assert!(
            matches!(&error, EngineError::Internal(m) if m.contains("hold token 1")),
            "{error}"
        );
        assert_eq!(alone(&rt, fine, Some(40)).text, expected, "after {after}");
        assert_eq!(rt.failure(), None);
        assert_eq!(snapshot(&rt).counters.requests_faulted, 1, "after {after}");
    }
}

#[test]
fn a_failing_warm_up_step_reports_the_device_and_the_cause() {
    let model = model(|_| {});
    let host = HostExecutor::new(model.clone(), model.config().max_rows, 4).failing_at(2);
    let config = RuntimeConfig { max_slots: 4, ..RuntimeConfig::default() };
    let error = Runtime::start(model.clone(), Box::new(host), config).unwrap_err();
    assert_eq!(error.to_string(), "device 0: injected failure");
}

#[test]
fn stats_can_be_taken_and_reset_while_running() {
    let model = model(|_| {});
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(100)));
    let handle = start(&rt, request("measure", Some(100))).unwrap();
    handle.finish();
    let taken = rt.take_snapshot().unwrap();
    assert!(taken.counters.steps >= 50 && taken.counters.tokens == 100, "{taken}");
    let after = rt.snapshot().unwrap();
    assert_eq!(after.counters.steps, 0, "taking the snapshot started the count afresh");
    assert!(taken.to_string().contains("accept/commit"));
}

#[test]
fn many_requests_with_random_sizes_arriving_at_random_times_all_end_correctly() {
    let model = model(repeating);
    let rt = runtime_with(&model, config(true, 4096), |e| e.with_delay(Duration::from_micros(200)));
    let mut rng = Rng(2024);
    let jobs: Vec<(String, u32)> = (0..120)
        .map(|_| {
            let len = 1 + rng.below(120) as usize;
            (rng.prompt(len), 1 + rng.below(80) as u32)
        })
        .collect();
    let expected: Vec<Run> = {
        let reference = runtime(&model, false);
        jobs.iter().map(|(p, m)| alone(&reference, p, Some(*m))).collect()
    };
    let started = Mutex::new(Vec::new());
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut rng = Rng(77);
            for (i, (prompt, max)) in jobs.iter().enumerate() {
                started.lock().unwrap().push((i, start(&rt, request(prompt, Some(*max))).unwrap()));
                std::thread::sleep(Duration::from_micros(rng.below(600)));
            }
            done.store(true, Ordering::SeqCst);
        });
    });
    assert!(done.load(Ordering::SeqCst));
    for (i, handle) in started.into_inner().unwrap() {
        assert_eq!(handle.finish(), expected[i], "request {i}");
    }
    let s = snapshot(&rt);
    assert_eq!(s.pages_free, s.pages_capacity);
    assert!(matches!(
        Event::Done { finish: FinishReason::Length, usage: Default::default() },
        Event::Done { .. }
    ));
}

#[test]
fn a_steady_batch_still_finds_out_that_drafts_are_cheap() {
    // Four requests with prompts of one token, started together: every step
    // has the same four rows, and the step time model cannot tell a cost per
    // step from a cost per row (it has seen one step size only). Drafting must
    // not stay off for ever because of that.
    let model = model(|c| {
        drafter(c, &[0.9, 0.8, 0.7]);
        c.context.epoch = 0;
        c.context.buckets = 512;
    });
    let run = |speculation| {
        let rt = runtime_with(&model, config(speculation, 4096), |e| {
            e.with_delay(Duration::from_micros(200))
        });
        let handles: Vec<Handle> = (0..4)
            .map(|i| start(&rt, request(["a", "b", "c", "d"][i], Some(300))).unwrap())
            .collect();
        let runs: Vec<Run> = handles.into_iter().map(Handle::finish).collect();
        (runs, snapshot(&rt).counters)
    };
    let ((plain_runs, plain), (drafted_runs, drafted)) = (run(false), run(true));
    assert_eq!(drafted_runs, plain_runs, "the text is the same");
    assert!(drafted.drafts_accepted > 300, "{drafted:?}");
    assert!(
        drafted.steps * 100 < plain.steps * 60,
        "{} steps against {} without drafts",
        drafted.steps,
        plain.steps
    );
}

// --- prompts next to generation ----------------------------------------------

/// What a step carried, as the observer sees the record.
#[derive(Clone, Copy, Debug)]
struct Seen {
    rows: u32,
    /// The rows of segments that are a prompt's: certain, and more than one.
    prompt_rows: u32,
    /// Segments that are the newest token of a sequence, without drafts.
    riders: u32,
    /// Windows that verify drafts (their rows are not certain).
    windows: u32,
}

type Steps = Arc<Mutex<Vec<Seen>>>;

fn watch(steps: &Steps) -> impl FnMut(&ares_runtime::RecordView<'_>) + Send + 'static {
    let steps = steps.clone();
    move |record| {
        // A step that only drafts (the chains of the model's own drafter)
        // runs no row: the steps watched are those that do.
        if record.drafts_only() {
            return;
        }
        let mut seen = Seen { rows: record.rows(), prompt_rows: 0, riders: 0, windows: 0 };
        for i in 0..record.segments() {
            let segment = record.segment(i);
            match (segment.direct, segment.n_rows) {
                (false, _) => seen.windows += 1,
                (true, 1) => seen.riders += 1,
                (true, n) => seen.prompt_rows += n,
            }
        }
        steps.lock().unwrap().push(seen);
    }
}

/// A runtime whose steps cost what a device's do, a pass over the weights and
/// a little for every row, with a sequence that is generating (and drafting).
/// The executor says what each step cost, so the turns of prompts and rounds
/// are taken from exactly these prices; it also takes the time, so that the
/// prompts of a test arrive while the sequence generates. The sequence has no
/// limit but the pool, which it would take twenty seconds of steps to fill:
/// it generates for as long as a test goes on, and [`end`] checks that it did.
/// Prompts leave it `floor` tokens a second.
fn generating(steps: &Steps, floor: f64) -> (Runtime, Handle) {
    generating_at(steps, floor, 0)
}

/// The same, the sequence of priority `priority`.
fn generating_at(steps: &Steps, floor: f64, priority: i32) -> (Runtime, Handle) {
    let model = model(|c| {
        repeating(c);
        roomy(c);
        c.max_rows = 128;
    });
    let observer = watch(steps);
    let config = RuntimeConfig { generation_floor: floor, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        e.with_row_cost(Duration::from_micros(3000), Duration::from_micros(30))
            .with_observer(observer)
    });
    let sequence =
        GenerateRequest { lora: None, priority, ..request("a sequence that goes on", None) };
    let generating = start(&rt, sequence).unwrap();
    generating.wait_for_text(60);
    (rt, generating)
}

/// Ends the sequence of [`generating`], which was generating to the last.
fn end(rt: Runtime, generating: Handle) {
    rt.cancel(generating.id);
    assert_eq!(generating.finish().finish, FinishReason::Cancelled, "it generated all the while");
    rt.shutdown();
}

#[test]
fn a_prompt_next_to_a_drafting_sequence_is_read_in_pieces_without_draft_rows() {
    let steps: Steps = Arc::default();
    // A floor the rounds cannot reach: half of the time goes to rounds (at 20
    // tokens a second the token that rides along in a piece of a few
    // milliseconds keeps the floor on its own).
    let (rt, generating) = generating(&steps, 1e6);
    let before = steps.lock().unwrap().len();
    let long = start(&rt, request(&Rng(5).prompt(1000), Some(1))).unwrap();
    long.finish();
    let after = steps.lock().unwrap().len();
    let ours: Vec<Seen> = steps.lock().unwrap()[before..after].to_vec();
    let pieces: Vec<&Seen> = ours.iter().filter(|s| s.prompt_rows > 0).collect();
    assert_eq!(pieces.iter().map(|s| s.prompt_rows).sum::<u32>(), 1000, "the whole prompt");
    // A piece is a step of its own: the prompt's rows and the newest token of
    // the sequence that generates, never a window of drafts.
    assert!(pieces.iter().all(|s| s.windows == 0), "{pieces:?}");
    assert!(pieces.iter().all(|s| s.rows <= 128), "{pieces:?}");
    assert!(
        pieces.iter().all(|s| s.riders == 1),
        "the sequence goes on in every piece: {pieces:?}"
    );
    // The sequence went on in rounds of drafts between the pieces.
    assert!(ours.iter().any(|s| s.windows > 0 && s.rows > 1), "{ours:?}");
    end(rt, generating);
}

#[test]
fn a_long_prompt_leaves_generation_its_floor_and_at_most_half_of_the_time() {
    // The cost the executor charges, which is what the conductor books.
    let ms = |s: &Seen| 3.0 + 0.03 * f64::from(s.rows);
    // The time of the rounds against the prompt's while a prompt is read.
    let owed = |floor: f64| {
        let steps: Steps = Arc::default();
        let (rt, generating) = generating(&steps, floor);
        let before = steps.lock().unwrap().len();
        start(&rt, request(&Rng(6).prompt(2400), Some(1))).unwrap().finish();
        let after = steps.lock().unwrap().len();
        let ours: Vec<Seen> = steps.lock().unwrap()[before..after].to_vec();
        let prompt: f64 = ours.iter().filter(|s| s.prompt_rows > 0).map(ms).sum();
        let rounds: f64 = ours.iter().filter(|s| s.prompt_rows == 0).map(ms).sum();
        end(rt, generating);
        rounds / prompt
    };
    // A floor the rounds cannot reach: generation gets as much time as the
    // prompt, and no more.
    let half = owed(1e6);
    assert!((0.8..1.25).contains(&half), "the sequence had {half:.2} of the prompt's time");
    // No floor: the prompt's pieces come one after the other, the sequence
    // riding along (a round or two at the start and the end).
    let none = owed(0.0);
    assert!(none < 0.1, "the sequence had {none:.2} of the prompt's time");
}

#[test]
fn a_prompt_of_a_worse_priority_takes_less_beside_generation_of_a_better_one() {
    let ms = |s: &Seen| 3.0 + 0.03 * f64::from(s.rows);
    // The time of the rounds against the prompt's, at the default floor, for a
    // sequence of priority `generation` and a prompt of priority `prompt`.
    let owed = |generation: i32, prompt: i32| {
        let steps: Steps = Arc::default();
        let (rt, generating) =
            generating_at(&steps, RuntimeConfig::default().generation_floor, generation);
        let before = steps.lock().unwrap().len();
        let long = GenerateRequest {
            lora: None,
            priority: prompt,
            ..request(&Rng(6).prompt(2400), Some(1))
        };
        start(&rt, long).unwrap().finish();
        let after = steps.lock().unwrap().len();
        let ours: Vec<Seen> = steps.lock().unwrap()[before..after].to_vec();
        let prompt: f64 = ours.iter().filter(|s| s.prompt_rows > 0).map(ms).sum();
        let rounds: f64 = ours.iter().filter(|s| s.prompt_rows == 0).map(ms).sum();
        end(rt, generating);
        rounds / prompt
    };
    // Of the same priority the default floor is kept by the token that rides
    // along in each piece: the pieces come one after the other. A prompt that
    // outranks the sequence is read the same way. The floor is a rate of wall
    // time, so on a loaded machine a round or two come in (0.15 was seen at a
    // load of 40): the bound is far from the 1.6 that a worse prompt owes,
    // which is what the test is about.
    let level = owed(0, 0);
    assert!(level < 0.5, "the sequence had {level:.2} of the prompt's time");
    let ahead = owed(1, 0);
    assert!(ahead < 0.5, "the sequence had {ahead:.2} of the prompt's time");
    // A prompt of a worse priority owes the sequence twice the time it takes.
    let behind = owed(-1, 0);
    assert!((1.6..2.5).contains(&behind), "the sequence had {behind:.2} of the prompt's time");
}

#[test]
fn a_short_prompt_next_to_a_drafting_sequence_is_read_whole_in_the_next_step() {
    let steps: Steps = Arc::default();
    let (rt, generating) = generating(&steps, 20.0);
    for round in 0..4 {
        let before = steps.lock().unwrap().len();
        let short = start(&rt, request(&Rng(7 + round).prompt(60), Some(2))).unwrap();
        short.finish();
        let after = steps.lock().unwrap().len();
        let pieces =
            steps.lock().unwrap()[before..after].iter().filter(|s| s.prompt_rows > 0).count();
        assert_eq!(pieces, 1, "round {round}: a prompt of 60 rows is one piece");
    }
    end(rt, generating);
}

/// What a step costs on a device whose attention reads the cells before a
/// window once for a chain and with every row of a tree, and those before the
/// rows of a prompt with many rows at a time: 300 us for a pass over the
/// weights, and for a round 20 us a row and 1 us for 50 cells, for a step of a
/// prompt 300 us, 4 us a row and 1 us for 750 cells.
fn deep_cost(record: &ares_runtime::RecordView<'_>) -> Duration {
    let (mut us, mut prompt) = (300, false);
    for i in 0..record.segments() {
        let segment = record.segment(i);
        let at = u64::from(record.row(segment.row0).position);
        let rows = u64::from(segment.n_rows);
        us += if segment.direct && rows > 1 {
            prompt = true;
            4 * rows + at * rows / 750
        } else {
            20 * rows + at * if record.tree(i) { rows } else { 1 } / 50
        };
    }
    Duration::from_micros(us + if prompt { 300 } else { 0 })
}

/// A runtime on the device of [`deep_cost`], times `slow`, that reads prompts
/// 128 rows a step where they take at most 2 ms, with a sequence deep in its
/// context that generates in windows of drafts, `floor` tokens a second of it
/// beside a prompt.
fn deep_generating(
    steps: &Steps,
    floor: f64,
    slow: impl Fn(u32) -> u32 + Send + 'static,
) -> (Runtime, Handle) {
    let checkpoint = 64;
    let model = model(|c| {
        repeating(c);
        roomy(c);
        c.max_rows = 128;
        c.prefix_cache = Some(checkpoint);
        c.attention_span = u32::MAX;
    });
    let observer = watch(steps);
    let config = RuntimeConfig {
        generation_floor: floor,
        piece_ms: 2.0,
        window_rows: 8,
        warm_up: true,
        cache_ram: 1000 * checkpoint,
        checkpoint_prompt_interval: 2000,
        ..config(true, 8192)
    };
    let rt = runtime_with(&model, config, |e| {
        e.with_pool(8192, 16)
            .with_record_cost(move |record| deep_cost(record) * slow(record.rows()))
            .with_observer(observer)
    });
    let generating = start(&rt, request(&Rng(21).prompt(3000), None)).unwrap();
    generating.wait_for_text(200);
    (rt, generating)
}

/// The rows of the steps that read `prompt` beside the sequence that generates,
/// without the last, which has what is left.
fn pieces_of(rt: &Runtime, steps: &Steps, prompt: &str) -> Vec<u32> {
    let before = steps.lock().unwrap().len();
    start(rt, request(prompt, Some(1))).unwrap().finish();
    let mut rows: Vec<u32> = steps.lock().unwrap()[before..]
        .iter()
        .filter(|s| s.prompt_rows > 0)
        .map(|s| s.rows)
        .collect();
    rows.pop();
    rows
}

/// A piece of prompt beside a reply is the largest whole number of the model's tiles that fits
/// the time bound, and not half of a step that does not: with 20 us a row 1024 rows take 20 ms
/// and 768 take 15, over a bound of 14, and 640 fit it with 13.
#[test]
fn a_piece_beside_a_reply_is_as_many_tiles_as_fit_its_time() {
    for (multiple, piece) in [(128, 640), (0, 512)] {
        let steps: Steps = Arc::default();
        let model = model(|c| {
            roomy(c);
            c.max_rows = 1024;
            c.piece_multiple = multiple;
        });
        let config = RuntimeConfig { piece_ms: 14.0, warm_up: true, ..config(false, 8192) };
        let observer = watch(&steps);
        let rt = runtime_with(&model, config, |e| {
            e.with_pool(8192, 16)
                .with_record_cost(|record| Duration::from_micros(20 * u64::from(record.rows())))
                .with_observer(observer)
        });
        let generating = start(&rt, request(&Rng(21).prompt(30), None)).unwrap();
        generating.wait_for_text(20);
        let rows = pieces_of(&rt, &steps, &Rng(22).prompt(12_000));
        // The next size up is tried once, where it was never measured.
        let usual = rows.iter().filter(|rows| **rows == piece).count();
        assert!(usual + 2 >= rows.len(), "tiles of {multiple}: {rows:?}");
        assert!(rows.iter().all(|rows| *rows <= piece + 128), "tiles of {multiple}: {rows:?}");
    }
}

/// A prompt read alone takes the widest step, or where the loader chose that width itself as many
/// tiles as fit its bound, and never fewer rows than it named: with 20 us a row 1024 rows take
/// 20 ms and 768 take 15, over a bound of 14, and 640 fit it with 13; with 60 us 512 take 31 ms
/// and go all the same. A request that comes meanwhile waits for the step.
#[test]
fn a_prompt_alone_takes_a_wider_step_only_within_its_time() {
    for (us, lone_rows, widest) in [(20, 0, 1024), (20, 512, 640), (60, 512, 512)] {
        let steps: Steps = Arc::default();
        let model = model(|c| {
            roomy(c);
            c.max_rows = 1024;
            c.piece_multiple = 128;
        });
        let config =
            RuntimeConfig { lone_rows, lone_ms: 14.0, warm_up: true, ..config(false, 8192) };
        let observer = watch(&steps);
        let rt = runtime_with(&model, config, |e| {
            e.with_pool(8192, 16)
                .with_record_cost(move |record| {
                    Duration::from_micros(us * u64::from(record.rows()))
                })
                .with_observer(observer)
        });
        let rows = pieces_of(&rt, &steps, &Rng(23).prompt(12_000));
        // The next size up is tried once, where it was never measured.
        let usual = rows.iter().filter(|r| **r == widest).count();
        assert!(usual > 1 && usual + 1 >= rows.len(), "{us} us a row, {lone_rows}: {rows:?}");
        assert!(rows.iter().all(|r| *r <= widest + 128), "{us} us a row, {lone_rows}: {rows:?}");
    }
}

/// A short prompt that comes while a long one is read shares a step of only the rows it needs,
/// where the model's smaller steps cost little more a row: 30 rows in 128, and not in the 640 that
/// fit the time bound, whose rest the long prompt would fill. The long one then goes on alone in
/// its widest steps.
#[test]
fn a_short_prompt_does_not_wait_for_the_rows_of_the_long_one_beside_it() {
    for (multiple, shared) in [(128, 128), (0, 512)] {
        let steps: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
        let model = model(|c| {
            roomy(c);
            c.max_rows = 1024;
            c.piece_multiple = multiple;
        });
        let config = RuntimeConfig { piece_ms: 14.0, warm_up: true, ..config(false, 8192) };
        let seen = steps.clone();
        let rt = runtime_with(&model, config, |e| {
            e.with_pool(8192, 16)
                .with_record_cost(|record| Duration::from_micros(20 * u64::from(record.rows())))
                .with_observer(move |record: &ares_runtime::RecordView<'_>| {
                    let rows = (0..record.segments()).map(|i| record.segment(i).n_rows);
                    seen.lock().unwrap().push(rows.collect());
                })
        });
        let before = steps.lock().unwrap().len();
        let long = start(&rt, request(&Rng(24).prompt(30_000), Some(1))).unwrap();
        while steps.lock().unwrap().len() < before + 3 {
            std::thread::yield_now();
        }
        start(&rt, request(&Rng(25).prompt(30), Some(1))).unwrap().finish();
        long.finish();
        let steps = steps.lock().unwrap();
        let both = steps[before..].iter().position(|rows| rows.len() == 2).expect("a shared step");
        let steps = &steps[before + both..];
        assert_eq!(steps[0].iter().sum::<u32>(), shared, "tiles of {multiple}: {:?}", steps[0]);
        assert!(steps[1..].iter().any(|rows| rows == &[1024]), "tiles of {multiple}: {steps:?}");
    }
}

/// A long prompt of a better priority than a short one that waits is read in full pieces: the
/// planner gives it every row, so a step as small as the short one needs would only slow it. The
/// short one gets its rows once the long one leaves some.
#[test]
fn a_short_prompt_of_a_worse_priority_does_not_make_the_steps_of_a_long_one_small() {
    let steps: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
    let model = model(|c| {
        roomy(c);
        c.max_rows = 1024;
        c.piece_multiple = 128;
    });
    let config = RuntimeConfig { piece_ms: 14.0, warm_up: true, ..config(false, 8192) };
    let seen = steps.clone();
    let rt = runtime_with(&model, config, |e| {
        e.with_pool(8192, 16)
            .with_record_cost(|record| Duration::from_micros(20 * u64::from(record.rows())))
            .with_observer(move |record: &ares_runtime::RecordView<'_>| {
                let rows = (0..record.segments()).map(|i| record.segment(i).n_rows);
                seen.lock().unwrap().push(rows.collect());
            })
    });
    let before = steps.lock().unwrap().len();
    let ranked = |prompt: &str, priority| GenerateRequest { priority, ..request(prompt, Some(1)) };
    let long = start(&rt, ranked(&Rng(24).prompt(30_000), -1)).unwrap();
    while steps.lock().unwrap().len() < before + 3 {
        std::thread::yield_now();
    }
    start(&rt, ranked(&Rng(25).prompt(30), 0)).unwrap().finish();
    long.finish();
    let steps = steps.lock().unwrap();
    let rows: Vec<u32> = steps[before..].iter().map(|rows| rows.iter().sum()).collect();
    assert!(rows.iter().filter(|rows| (512..1024).contains(*rows)).count() > 10, "{rows:?}");
    // The end of the long prompt, and the short one if it is not in that step.
    assert!(rows.iter().filter(|rows| **rows < 512).count() <= 2, "{rows:?}");
}

#[test]
fn what_a_cell_costs_the_rounds_does_not_halve_the_steps_of_a_prompt() {
    // The turns of agents: 800 rows each on top of 2000 cells the cache has. 128
    // of them take 1.8 ms at the most, below the bound of 2. The rounds of two
    // sequences beside them, one deep in its context and one not, pay fifteen
    // times as much for a cell: one price for both had the steps of the prompts
    // halved, and nothing said again what 128 rows cost.
    let steps: Steps = Arc::default();
    let (rt, generating) = deep_generating(&steps, 1e6, |_| 1);
    let shallow = start(&rt, request(&Rng(22).prompt(500), None)).unwrap();
    let shared = Rng(30).prompt(2000);
    pieces_of(&rt, &steps, &format!("{shared}{}", Rng(31).prompt(100)));
    for turn in 0..8 {
        // Rounds run between the turns.
        generating.wait_for_text(400);
        let rows = pieces_of(&rt, &steps, &format!("{shared}{}", Rng(32 + turn).prompt(800)));
        assert!((6..=8).contains(&rows.len()), "turn {turn}: {rows:?}");
        assert!(rows.iter().filter(|rows| **rows < 128).count() <= 1, "turn {turn}: {rows:?}");
    }
    rt.cancel(shallow.id);
    shallow.finish();
    end(rt, generating);
}

#[test]
fn a_size_of_a_prompts_steps_that_was_given_up_is_tried_again_and_taken_back() {
    // The machine does something else for a while: steps of 128 rows take
    // five times what they cost, which is above the bound.
    let busy = Arc::new(AtomicBool::new(false));
    let steps: Steps = Arc::default();
    let slow = busy.clone();
    let (rt, generating) = deep_generating(&steps, 0.0, move |rows| {
        if rows == 128 && slow.load(Ordering::Relaxed) { 5 } else { 1 }
    });
    assert!(pieces_of(&rt, &steps, &Rng(40).prompt(2000)).iter().all(|rows| *rows == 128));
    busy.store(true, Ordering::Relaxed);
    let given_up = pieces_of(&rt, &steps, &Rng(41).prompt(4000));
    assert_eq!(given_up.last(), Some(&64), "{given_up:?}");
    busy.store(false, Ordering::Relaxed);
    // Nothing runs 128 rows any more that could say what they cost now. 256
    // steps for prompts after the last of them (some ran while the machine was
    // busy) their price is old, and they are tried at the price of 64; that
    // step measures them, and they stay.
    let mut rows = Vec::new();
    for seed in 0..8 {
        rows.extend(pieces_of(&rt, &steps, &Rng(50 + seed).prompt(3000)));
    }
    let back = rows.iter().position(|rows| *rows == 128).expect("128 rows are tried again");
    assert!((150..=ares_sched::PRICE_OLD as usize + 1).contains(&back), "after {back} steps");
    // (A step ends early where a checkpoint is due: 96 rows.)
    assert!(rows[back..].iter().all(|rows| *rows > 64), "{:?}", &rows[back..]);
    end(rt, generating);
}

#[test]
fn a_floor_of_generation_that_is_no_rate_is_refused_at_start() {
    let model = model(|_| {});
    for floor in [-1.0, f64::NAN, f64::INFINITY] {
        let host = HostExecutor::new(model.clone(), model.config().max_rows, 4);
        let config = RuntimeConfig { max_slots: 4, generation_floor: floor, ..config(true, 64) };
        let error = Runtime::start(model.clone(), Box::new(host), config).unwrap_err();
        assert!(error.to_string().contains("must be 0 or more"), "{floor}: {error}");
    }
}

// --- the draft policy -------------------------------------------------------

/// A device whose weight kernels read their rows in launches of eight: a step
/// costs 3 ms and 0.03 ms a row, and 3 ms more from the ninth row on and again
/// from the seventeenth. A link of the MTP block's chain costs 0.3 ms.
fn launches(rows: u32) -> Duration {
    Duration::from_micros(3000 + 30 * u64::from(rows) + 3000 * u64::from(rows.div_ceil(8) - 1))
}

fn launches_ms(rows: u32) -> f64 {
    launches(rows).as_secs_f64() * 1e3
}

/// A model whose MTP block is right this often and whose text gives the
/// n-gram drafter nothing, so that every draft is the block's.
fn drafting_model(accuracy: &[f64], max_rows: u32) -> Arc<SyntheticModel> {
    model(|c| {
        never_repeating(c);
        c.mtp_links = 15;
        c.mtp_accuracy = accuracy.to_vec();
        c.max_rows = max_rows;
        c.context_length = 2048;
    })
}

/// A runtime on the device of [`launches`]. The executor tells the conductor
/// what each step cost and takes no time for it: the prices the policy sees
/// are exactly these, on a machine however busy, so its choices can be
/// checked to the row.
fn drafting_runtime(
    accuracy: &[f64],
    window: u32,
    warm_up: bool,
    steps: Option<&Steps>,
) -> (Runtime, Arc<SyntheticModel>) {
    let model = drafting_model(accuracy, 64);
    let observer = steps.map(watch);
    let config = RuntimeConfig { window_rows: window, warm_up, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        let e = e
            .with_step_cost(launches)
            .with_link_cost(Duration::from_micros(300))
            .without_sleeping();
        match observer {
            Some(observer) => e.with_observer(observer),
            None => e,
        }
    });
    (rt, model)
}

/// The windows the policy made, by the number of drafts they verified: `[source][drafts]`.
fn lengths(rt: &Runtime) -> [[u64; 17]; ares_runtime::DRAFT_SOURCES] {
    snapshot(rt).counters.draft_lengths
}

#[test]
fn a_model_with_no_drafter_does_not_speculate_and_the_ngram_drafter_does_not_run_alone() {
    // Text that repeats exactly, which the n-gram drafter would copy.
    let model = model(|c| {
        c.context.window = 1;
        c.context.epoch = 0;
        c.context.buckets = 512;
    });
    let rt = runtime_with(&model, RuntimeConfig { window_rows: 8, ..config(true, 4096) }, |e| e);
    alone(&rt, "a text that loops", Some(300));
    let c = snapshot(&rt).counters;
    assert_eq!((c.draft_rows, c.drafts_accepted), (0, 0), "{c:?}");
    // A token a row: the first came from the prompt's last row.
    assert_eq!(c.tokens, c.window_rows + 1, "{c:?}");
}

#[test]
fn a_window_of_one_row_is_no_speculation_even_for_a_model_with_a_drafter_and_text_that_repeats() {
    // What `--drafters none` makes of a model whose file has an MTP block.
    let model = model(repeating);
    let rt = runtime(&model, false);
    alone(&rt, "a text that loops", Some(300));
    let c = snapshot(&rt).counters;
    assert_eq!((c.draft_rows, c.drafts_accepted), (0, 0), "{c:?}");
    // The same model and text with room for a window do draft: it is the room
    // that was missing, not the text.
    let rt = runtime_with(&model, config(true, 4096), |e| {
        e.with_delay(Duration::from_micros(200)).without_sleeping()
    });
    alone(&rt, "a text that loops", Some(300));
    assert!(snapshot(&rt).counters.drafts_accepted > 100);
}

#[test]
fn the_ngram_drafter_joins_the_model_drafter_when_there_is_one() {
    let model = model(never_repeating);
    // A step costs the same whatever it carries, and the executor says so.
    let rt = runtime_with(&model, RuntimeConfig { window_rows: 8, ..config(true, 4096) }, |e| {
        e.with_delay(Duration::from_micros(200)).without_sleeping()
    });
    alone(&rt, "written twice", Some(200));
    let before = snapshot(&rt).counters;
    alone(&rt, "written twice", Some(200));
    let c = snapshot(&rt).counters;
    // The MTP block is never right here: what is drafted and accepted
    // comes from the n-gram drafter in the first request's text.
    assert!(c.drafts_accepted_at[0].iter().sum::<u64>() > 150, "{c:?}");
    assert_eq!(c.drafts_accepted_at[1].iter().sum::<u64>(), 0, "{c:?}");
    assert!(c.steps - before.steps < 80, "{c:?}");
}

/// The request's own counts of its drafts by source and position are the engine's counters for
/// the request that ran alone (`Usage::drafts`, which the server writes into its log at trace
/// level).
#[test]
fn a_request_counts_its_drafts_by_source_and_position_as_the_engine_does() {
    let model = model(never_repeating);
    let rt = runtime_with(&model, RuntimeConfig { window_rows: 8, ..config(true, 4096) }, |e| {
        e.with_delay(Duration::from_micros(200)).without_sleeping()
    });
    alone(&rt, "written twice", Some(200));
    let before = snapshot(&rt).counters;
    let run = alone(&rt, "written twice", Some(200));
    let c = snapshot(&rt).counters;
    let drafts = run.usage.drafts.expect("the engine counts the request's drafts");
    let by_source = drafts.by_source.as_ref().expect("a request with drafts has them by source");
    for source in 0..ares_runtime::DRAFT_SOURCES {
        for at in 0..ares_runtime::DRAFT_POSITIONS {
            assert_eq!(
                u64::from(by_source[source].tested[at]),
                c.drafts_tested_at[source][at] - before.drafts_tested_at[source][at],
                "tested at {at} of source {source}: {by_source:?}"
            );
            assert_eq!(
                u64::from(by_source[source].accepted[at]),
                c.drafts_accepted_at[source][at] - before.drafts_accepted_at[source][at],
                "accepted at {at} of source {source}: {by_source:?}"
            );
        }
    }
    // The n-gram drafter made them, and the sums agree with the request's totals.
    assert!(by_source[0].windows > 0 && by_source[0].accepted.iter().sum::<u32>() > 150);
    assert_eq!(by_source[1], ares_api::SourceDrafts::default());
    let accepted: u32 = by_source.iter().flat_map(|s| s.accepted).sum();
    assert_eq!(accepted, drafts.accepted, "{drafts:?}");
    assert_eq!(by_source.iter().map(|s| s.windows).sum::<u32>(), drafts.windows, "{drafts:?}");
    // A request that drafted nothing has none.
    let rt = runtime(&model, false);
    let drafts = alone(&rt, "a text", Some(20)).usage.drafts.expect("counted");
    assert_eq!((drafts.proposed, drafts.by_source.is_none()), (0, true));
}

#[test]
fn the_model_hears_once_that_the_steps_that_measure_are_done() {
    // Their picks are no text's: Flash-Next's heat learns nothing from them.
    let (rt, model) = drafting_runtime(&[0.5], 8, true, None);
    alone(&rt, "a text", Some(20));
    assert_eq!(model.measured_calls(), 1);
    let (rt, model) = drafting_runtime(&[0.5], 8, false, None);
    alone(&rt, "a text", Some(20));
    assert_eq!(model.measured_calls(), 0);
}

#[test]
fn drafts_are_as_long_as_they_pay_and_stop_at_the_edge_of_a_launch() {
    // An MTP block that is right nearly always: seven links fill the eight
    // rows of a launch, and a second launch costs more than the rows after it
    // are worth.
    let steps: Steps = Arc::default();
    let (rt, _) = drafting_runtime(&[0.97], 16, true, Some(&steps));
    let warm_up = steps.lock().unwrap().len();
    alone(&rt, "a long and easy text", Some(400));
    let windows: Vec<u32> =
        steps.lock().unwrap()[warm_up..].iter().filter(|s| s.windows > 0).map(|s| s.rows).collect();
    // The estimate starts from the belief and grows with every draft that is
    // accepted, and so do the windows, to the eight rows of a launch and
    // never to a ninth. From there every window is exactly the launch, up to
    // the last, which the end of the request may cut short.
    assert!(windows.iter().all(|rows| *rows <= 8), "{windows:?}");
    let full = windows.iter().position(|rows| *rows == 8).expect("a window of a whole launch");
    assert!(full <= 12, "the policy took {full} windows to learn: {windows:?}");
    let settled = &windows[full..windows.len() - 1];
    assert!(settled.len() >= 40 && settled.iter().all(|rows| *rows == 8), "{windows:?}");
    let l = lengths(&rt)[1];
    assert!(l[8..].iter().all(|n| *n == 0), "{l:?}");

    // One that is right a third of the time stops sooner, from the first
    // window on: no window verifies more than three drafts.
    let (rt, _) = drafting_runtime(&[0.33], 16, true, None);
    alone(&rt, "a hard text", Some(400));
    let l = lengths(&rt)[1];
    let windows: u64 = l.iter().sum();
    // (A size that has not run for long is tried again, twice at most: the
    // longer windows are those trials and no more.)
    assert!(windows > 100 && l[4..].iter().all(|n| *n <= 2), "{l:?}");
    assert!(l[4..].iter().sum::<u64>() * 20 < windows, "{l:?}");

    // One that is never right is tried a few times and then hardly at all, as
    // in the scheduler's test of the back-off with the same prices.
    let (rt, _) = drafting_runtime(&[0.0], 16, true, None);
    alone(&rt, "an impossible text", Some(400));
    let c = snapshot(&rt).counters;
    let tries: u64 = c.draft_lengths[1].iter().sum();
    assert!((2..=20).contains(&tries), "{tries} windows with drafts: {c:?}");
    assert_eq!(c.drafts_accepted, 0, "{c:?}");
}

/// The rows of the windows the steps after the first `from` made.
fn window_rows(steps: &Steps, from: usize) -> Vec<u32> {
    steps.lock().unwrap()[from..].iter().filter(|s| s.windows > 0).map(|s| s.rows).collect()
}

#[test]
fn a_late_step_does_not_price_a_window_out() {
    // The device of `launches`, on a machine that now and then does something
    // else: the next `late` steps take a hundred times what they cost.
    let late = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let steps: Steps = Arc::default();
    let model = drafting_model(&[0.97], 64);
    let config = RuntimeConfig { window_rows: 16, warm_up: true, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        let late = late.clone();
        e.with_step_cost(move |rows| {
            let hit =
                late.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok();
            launches(rows) * if hit { 100 } else { 1 }
        })
        .with_link_cost(Duration::from_micros(300))
        .without_sleeping()
        .with_observer(watch(&steps))
    });
    // The policy settles on windows of the eight rows of a launch.
    alone(&rt, "a long and easy text", Some(200));
    let settled = steps.lock().unwrap().len();
    assert_eq!(window_rows(&steps, settled - 10)[..8], [8; 8]);
    // A step of eight rows takes 300 ms where it costs 3: the price of eight
    // rows is the mean of its last eight steps without the largest, so it
    // has not moved, and every window after it is eight rows as before.
    late.store(1, Ordering::Relaxed);
    alone(&rt, "another long and easy text", Some(200));
    assert_eq!(late.load(Ordering::Relaxed), 0);
    let after = window_rows(&steps, settled);
    assert!(
        after.len() > 20 && after[..after.len() - 1].iter().all(|rows| *rows == 8),
        "{after:?}"
    );
    let now = snapshot(&rt).step_ms;
    let eight = now.iter().find(|(rows, _)| *rows == 8).map(|(_, ms)| *ms).expect("measured");
    assert!((eight - launches_ms(8)).abs() < 1e-9, "{now:?}");
}

#[test]
fn windows_priced_out_on_a_cold_start_are_tried_again_and_chosen_when_they_pay() {
    // A device whose rows are dear while it is cold (9 ms a row on top of
    // 3 ms: no draft pays for its row) and cost what `launches` says once it
    // is warm. The warm-up measures it cold.
    let warm = Arc::new(AtomicBool::new(false));
    let steps: Steps = Arc::default();
    let model = drafting_model(&[0.97], 64);
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        let warm = warm.clone();
        e.with_step_cost(move |rows| {
            if warm.load(Ordering::Relaxed) {
                launches(rows)
            } else {
                Duration::from_millis(3 + 9 * u64::from(rows))
            }
        })
        .with_link_cost(Duration::from_micros(300))
        .without_sleeping()
        .with_observer(watch(&steps))
    });
    let cold = snapshot(&rt).calibration.expect("a warm-up").step_ms;
    assert_eq!(cold[..3], [(1, 12.0), (2, 21.0), (3, 30.0)]);
    let warm_up = steps.lock().unwrap().len();
    warm.store(true, Ordering::Relaxed);
    alone(&rt, "a long and easy text", Some(700));
    // For as long as the windows' prices are current nothing is drafted: a
    // row that costs 9 ms is not worth a draft. After 256 rounds (the step of
    // the prompt before them is none) they are old and tried at the price of
    // the one row that runs, and from the first trial on the windows are
    // measured warm and chosen: the whole launch, once the drafts have shown how
    // good they are.
    let seen: Vec<Seen> = steps.lock().unwrap()[warm_up..].to_vec();
    let first = seen.iter().position(|s| s.windows > 0).expect("a window");
    assert_eq!(first, ares_sched::PRICE_OLD as usize + 2, "the first window");
    let rows: Vec<u32> = seen[first..].iter().map(|s| s.rows).collect();
    let full = rows.iter().position(|rows| *rows == 8).expect("a window of a whole launch");
    assert!(full <= 12, "{rows:?}");
    assert!(rows[full..rows.len() - 1].iter().all(|rows| *rows == 8), "{rows:?}");
    // And the table says what the device costs now.
    let now = snapshot(&rt).step_ms;
    for rows in [1, 4, 8] {
        let price = now.iter().find(|(n, _)| *n == rows).map(|(_, ms)| *ms).expect("measured");
        assert!((price - launches_ms(rows)).abs() < 1e-9, "{rows} rows: {now:?}");
    }
}

/// The same cold start, and the owner says that the prices are old once the
/// device is warm (a server whose tiers of experts were filled after the
/// warm-up): the windows are tried from the first steps on, and chosen.
#[test]
fn windows_priced_out_on_a_cold_start_are_tried_at_once_when_the_prices_are_aged() {
    let warm = Arc::new(AtomicBool::new(false));
    let steps: Steps = Arc::default();
    let model = drafting_model(&[0.97], 64);
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        let warm = warm.clone();
        e.with_step_cost(move |rows| {
            if warm.load(Ordering::Relaxed) {
                launches(rows)
            } else {
                Duration::from_millis(3 + 9 * u64::from(rows))
            }
        })
        .with_link_cost(Duration::from_micros(300))
        .without_sleeping()
        .with_observer(watch(&steps))
    });
    let warm_up = steps.lock().unwrap().len();
    warm.store(true, Ordering::Relaxed);
    rt.age_prices();
    alone(&rt, "a long and easy text", Some(300));
    let seen: Vec<Seen> = steps.lock().unwrap()[warm_up..].to_vec();
    let first = seen.iter().position(|s| s.windows > 0).expect("a window");
    // The prompt's step, and the first token's, which measures one row warm.
    assert!(first <= 2, "the first window at step {first}");
    let rows: Vec<u32> = seen[first..].iter().map(|s| s.rows).collect();
    let full = rows.iter().position(|rows| *rows == 8).expect("a window of a whole launch");
    assert!(full <= 12, "{rows:?}");
}

/// A model whose MTP block is right six times in ten at every link and
/// says so: 0.95 for a draft that is right and 0.15 for one that is wrong
/// (`sure`), or nothing.
fn unsure_drafts(sure: bool) -> (Run, ares_runtime::Snapshot) {
    let model = model(|c| {
        never_repeating(c);
        c.mtp_links = 7;
        c.mtp_accuracy = vec![0.6];
        c.mtp_probability = sure.then_some((0.95, 0.15));
        c.context_length = 2048;
    });
    // A step of 3 ms and 0.03 ms a row, a link of 0.3 ms: the chain is what
    // a window costs.
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        e.with_step_cost(launches).with_link_cost(Duration::from_micros(300)).without_sleeping()
    });
    let run = alone(&rt, "a text that is hard in places", Some(600));
    (run, snapshot(&rt))
}

#[test]
fn a_chain_ends_at_the_first_draft_its_drafter_is_unsure_of() {
    let (plain, without) = unsure_drafts(false);
    let (cut, with) = unsure_drafts(true);
    assert_eq!(cut.text, plain.text, "the windows decide speed, not the text");
    let (c, p) = (with.counters, without.counters);
    // The model's own drafts that were made, and those of them that were
    // accepted.
    let made = |c: &ares_runtime::Counters| {
        c.draft_lengths[1].iter().enumerate().map(|(len, n)| len as u64 * n).sum::<u64>()
    };
    let accepted = |c: &ares_runtime::Counters| c.drafts_accepted_at[1].iter().sum::<u64>();
    // A draft given 0.15 starts in the range whose chance is 2.5 in 16, and
    // a link pays when the chain reaches it with more than that (0.55 tokens
    // per millisecond, 0.3 ms, drafts right 0.6 of the time: 0.28): the chain
    // ends behind its first wrong draft, from the first window on. So a
    // window has one draft that is not accepted at most, every draft given
    // 0.95 was accepted and none given 0.15.
    let windows: u64 = c.draft_lengths[1].iter().sum();
    let wasted = made(&c) - accepted(&c);
    assert!(windows > 100 && wasted <= windows, "{c:?}");
    let (sure, unsure) = (15, 2);
    assert_eq!(c.model_tested_by_p[sure], c.model_accepted_by_p[sure]);
    assert_eq!((c.model_tested_by_p[unsure], c.model_accepted_by_p[unsure]), (wasted, 0));
    assert_eq!(accepted(&c), c.model_accepted_by_p[sure]);
    assert!(c.model_links_cut > 0, "{c:?}");
    // The drafter that says nothing makes every link it is asked for, so a
    // link is asked for only where the average draft pays for it; the one
    // that ends its chains itself is asked for more, makes them where its
    // drafts are sure, and gets more tokens out of a step.
    assert_eq!((p.model_links_cut, p.model_tested_by_p), (0, [0; 16]));
    let per_step = |c: &ares_runtime::Counters| c.tokens as f64 / c.steps as f64;
    eprintln!("RES tokens per step {:.3} with the cut, {:.3} without", per_step(&c), per_step(&p));
    assert!(per_step(&c) > 1.1 * per_step(&p), "{} {}", per_step(&c), per_step(&p));
    // What a step costs is known exactly here (3 ms, 0.03 ms a row, and the
    // chain): the same tokens take less time.
    let ms = |c: &ares_runtime::Counters| {
        c.steps as f64 * 3.0 + c.rows as f64 * 0.03 + c.model_draft_us as f64 / 1e3
    };
    assert_eq!(c.tokens, p.tokens);
    eprintln!("RES {:.1} ms with the cut, {:.1} ms without", ms(&c), ms(&p));
    assert!(ms(&c) < 0.95 * ms(&p), "{} ms with the cut, {} without", ms(&c), ms(&p));
}

/// The drafts of the MTP block that are right a window, of a server whose text `seed` makes.
/// The block is right 17 times in 20 at every link and says so, and a step of 24 ms and 0.7 ms
/// a row makes a link of 1.5 ms worth its time while the chain is sure.
fn right_a_window(seed: u64) -> f64 {
    let model = model(|c| {
        never_repeating(c);
        c.seed = seed;
        c.mtp_links = 7;
        c.mtp_accuracy = vec![0.85];
        c.mtp_probability = Some((0.95, 0.4));
        c.context_length = 2048;
    });
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        e.with_step_cost(|rows| Duration::from_micros(24_000 + 700 * u64::from(rows)))
            .with_link_cost(Duration::from_micros(1500))
            .without_sleeping()
    });
    alone(&rt, "a text that is easy to draft", Some(600));
    let c = snapshot(&rt).counters;
    let windows: u64 = c.draft_lengths[1].iter().sum();
    c.drafts_accepted_at[1].iter().sum::<u64>() as f64 / windows as f64
}

/// A position no chain gets to is never tested, so what the first tries of it said would stand
/// for as long as the server runs: two unlucky third links kept every chain at two (#500).
#[test]
fn a_few_unlucky_links_do_not_keep_the_chains_of_a_server_short() {
    let mut right: Vec<(f64, u64)> = (1..=40).map(|seed| (right_a_window(seed), seed)).collect();
    right.sort_by(|a, b| a.0.total_cmp(&b.0));
    let median = right[right.len() / 2].0;
    eprintln!("RES right drafts a window: least {:?}, median {median:.2}", &right[..4]);
    assert!(median > 3.0, "{right:?}");
    assert!(right[0].0 > 0.75 * median, "a server drafts poorly for its whole life: {right:?}");
}

#[test]
fn the_window_is_the_room_and_not_the_length() {
    let (rt, _) = drafting_runtime(&[0.97], 4, true, None);
    alone(&rt, "a long and easy text", Some(300));
    let l = lengths(&rt)[1];
    // Three drafts fit and three is what nearly every window takes; none has
    // more.
    let windows: u64 = l.iter().sum();
    assert!(l[3] > 60 && l[3] + 3 >= windows, "{l:?}");
    assert!(l[4..].iter().all(|n| *n == 0), "{l:?}");
}

#[test]
fn the_warm_up_measures_every_window_size_and_every_link_of_the_chain() {
    let steps: Steps = Arc::default();
    let (rt, model) = drafting_runtime(&[0.97], 8, true, Some(&steps));
    drop(rt);
    let seen = steps.lock().unwrap().clone();
    // The rows of a window, one to the most a step with drafts has, and a few
    // above up to a piece of prompt.
    let rows: std::collections::BTreeSet<u32> = seen.iter().map(|s| s.rows).collect();
    assert!((1..=model.max_rows().min(24)).all(|n| rows.contains(&n)), "{rows:?}");
    assert!(rows.contains(&32) && rows.contains(&model.prompt_rows()), "{rows:?}");
    // And chains of 1 to 7 links: windows of 2 to 8 rows whose drafts the
    // model fills in.
    assert!(seen.iter().filter(|s| s.windows > 0).count() >= 7, "{seen:?}");
}

#[test]
fn the_calibration_finds_the_edge_of_a_launch_and_the_cost_of_a_link() {
    let (rt, _) = drafting_runtime(&[0.97], 8, true, None);
    let calibration = snapshot(&rt).calibration.expect("the warm-up measured");
    // The table holds what the device charges for every size, to the edge:
    // eight rows are one launch and nine are two, 3 ms more.
    assert!(calibration.step_ms.len() >= 24, "{:?}", calibration.step_ms);
    for (rows, ms) in &calibration.step_ms {
        assert!((ms - launches_ms(*rows)).abs() < 1e-9, "{rows} rows: {ms} ms");
    }
    let step = |rows: u32| calibration.step_ms.iter().find(|(n, _)| *n == rows).unwrap().1;
    assert!((step(9) - step(8) - 3.03).abs() < 1e-9, "{:?}", calibration.step_ms);
    // A link of the chain costs 0.3 ms, however long the chain.
    let chain = &calibration.chain_ms[0];
    assert_eq!(chain.len(), 7, "{chain:?}");
    assert!(chain.iter().all(|(links, ms)| (ms / f64::from(*links) - 0.3).abs() < 1e-9));
    assert!(calibration.steps > 30 && calibration.seconds > 0.0, "{calibration:?}");
}

/// The steps that measure a price carry the adapters' starting scales on every row (finding 6
/// of the review of #443): a probe without them would price the model without its deltas.
#[test]
fn the_steps_that_measure_carry_the_scales_of_the_adapters() {
    let mut synthetic = SyntheticConfig::small(Split::Single, 1);
    synthetic.context_length = 512;
    synthetic.max_rows = 64;
    let model = Arc::new(SyntheticModel::new(synthetic).unwrap().with_lora(&[1.0, 0.5]));
    let measuring = Arc::new(AtomicBool::new(false));
    // The rows of each step that ran, with the scales of its rows, row after row.
    type Seen = Arc<Mutex<Vec<(u32, Vec<f32>)>>>;
    let seen: Seen = Arc::default();
    let rt = runtime_with(
        &model,
        RuntimeConfig { warm_up: false, warm_up_prices: false, ..config(true, 4096) },
        |e| {
            let (measuring, seen) = (measuring.clone(), seen.clone());
            e.with_step_cost(launches).without_sleeping().with_observer(move |view| {
                if measuring.load(Ordering::Relaxed) {
                    let scales = (0..view.rows())
                        .flat_map(|row| (0..2).map(move |a| (row, a)))
                        .map(|(row, a)| view.lora_scale(row, a).unwrap_or(f32::NAN))
                        .collect();
                    seen.lock().unwrap().push((view.rows(), scales));
                }
            })
        },
    );
    measuring.store(true, Ordering::Relaxed);
    rt.measure_prices().unwrap();
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty(), "the measurement ran steps");
    for (rows, scales) in seen.iter() {
        assert_eq!(scales.len(), *rows as usize * 2, "{rows} rows");
        for pair in scales.chunks(2) {
            assert_eq!(pair, [1.0, 0.5], "a row of a probe of {rows} rows");
        }
    }
}

/// An engine whose owner measures the price of a step later (#70): the warm-up runs its first
/// steps only, and [`Runtime::measure_prices`] measures what a step costs then, on what the
/// owner has made of the devices meanwhile (here a device that was slow at the start, as the
/// tiers of a mixture of experts are cold before they are filled). A text read before the
/// measurement is the same after it. That text ended with drafts in its last step, whose windows
/// the first step of the measurement commits (#231).
#[test]
fn the_owner_measures_the_prices_later_on_the_devices_as_they_are_then() {
    let model = drafting_model(&[0.97], 64);
    let filled = Arc::new(AtomicBool::new(false));
    let config = RuntimeConfig {
        window_rows: 8,
        warm_up: true,
        warm_up_prices: false,
        ..config(true, 4096)
    };
    let rt = runtime_with(&model, config, |e| {
        let filled = filled.clone();
        e.with_step_cost(move |rows| match filled.load(Ordering::Relaxed) {
            true => launches(rows),
            false => launches(rows) * 20,
        })
        .with_link_cost(Duration::from_micros(300))
        .without_sleeping()
    });
    assert_eq!(snapshot(&rt).calibration, None, "nothing measured at the start");
    assert_eq!(model.measured_calls(), 1, "the warm-up's steps teach the model nothing");
    let before = alone(&rt, "a text read before the measurement", Some(40));
    filled.store(true, Ordering::Relaxed);
    rt.measure_prices().unwrap();
    assert_eq!(model.measured_calls(), 2);
    let calibration = snapshot(&rt).calibration.expect("measured");
    assert!(calibration.step_ms.len() >= 24, "{:?}", calibration.step_ms);
    for (rows, ms) in &calibration.step_ms {
        assert!((ms - launches_ms(*rows)).abs() < 1e-9, "{rows} rows: {ms} ms");
    }
    assert!(calibration.held.is_empty(), "{:?}", calibration.held);
    assert_eq!(calibration.chain_ms[0].len(), 7, "{:?}", calibration.chain_ms);
    let after = alone(&rt, "a text read before the measurement", Some(40));
    assert_eq!(after.text, before.text);
    assert_eq!(after.usage.output_hash, before.usage.output_hash);
}

/// A device that is slow in the first runs of each step size (its driver compiles the kernels a
/// size runs for the first time, then improves their code, as with an empty shader cache: steps
/// of 4 to 8 rows cost twice their price in two runs in a row, #533) is priced at what the steps
/// take once they run as they will.
#[test]
fn the_prices_are_not_those_of_the_first_runs_of_a_size() {
    let model = drafting_model(&[0.97], 64);
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let runs: Arc<Mutex<std::collections::HashMap<u32, u32>>> = Arc::default();
    let rt = runtime_with(&model, config, |e| {
        let first_runs = move |rows: u32| {
            let mut runs = runs.lock().unwrap();
            let run = runs.entry(rows).or_insert(0);
            *run += 1;
            // The longest step (64 rows), which runs first, takes seconds then, and so does one
            // of few rows (3.2 s for 3.24 ms).
            launches(rows)
                * match (rows, *run) {
                    (64, 1) => 200,
                    (64, _) => 1,
                    (8, 1) => 1000,
                    (_, 1) => 4,
                    (_, 2) => 2,
                    _ => 1,
                }
        };
        e.with_step_cost(first_runs).with_link_cost(Duration::from_micros(300)).without_sleeping()
    });
    let calibration = snapshot(&rt).calibration.expect("the warm-up measured");
    for (rows, ms) in &calibration.step_ms {
        assert!((ms - launches_ms(*rows)).abs() < 1e-9, "{rows} rows: {ms} ms");
    }
    assert!(calibration.held.is_empty(), "{:?}", calibration.held);
}

/// A size that measures more than a size of more rows waited for something that was not its
/// work (on Flash-Next, an expert from the drive that the step of more rows then found in a
/// tier): its price is held to that of the larger one, so the prices rise with the rows, and
/// the calibration says what it measured.
#[test]
fn a_size_that_measures_more_than_a_larger_one_is_priced_as_that_one() {
    let model = drafting_model(&[0.97], 64);
    let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
    let slow = |rows: u32| match rows {
        2 => Duration::from_millis(40),
        rows => launches(rows),
    };
    let rt = runtime_with(&model, config, |e| {
        e.with_step_cost(slow).with_link_cost(Duration::from_micros(300)).without_sleeping()
    });
    let calibration = snapshot(&rt).calibration.expect("the warm-up measured");
    assert_eq!(calibration.held, [(2, 40.0)]);
    let step = |rows: u32| calibration.step_ms.iter().find(|(n, _)| *n == rows).unwrap().1;
    assert!((step(2) - launches_ms(3)).abs() < 1e-9, "{:?}", calibration.step_ms);
    assert!(calibration.step_ms.windows(2).all(|w| w[0].1 <= w[1].1), "{:?}", calibration.step_ms);
}

/// The measurement waits for no request: while one runs, it is refused, and the request is not
/// disturbed.
#[test]
fn the_prices_are_not_measured_while_a_request_runs() {
    let model = model(roomy);
    let rt = runtime(&model, false);
    let handle = start(&rt, request("a text that runs a while", None)).expect("accepted");
    wait_until("the request runs", &rt, |s| !s.is_empty());
    let error = rt.measure_prices().unwrap_err();
    assert!(error.to_string().contains("requests run"), "{error}");
    rt.cancel(handle.id);
    let run = handle.finish();
    assert_eq!(run.finish, FinishReason::Cancelled);
}

#[test]
fn the_conductor_measures_the_steps_of_an_executor_that_does_not_say_what_they_took() {
    // What a device does: the executor takes the time of a step and says
    // nothing, and the conductor measures the step with its own clock, at the
    // warm-up and for every step after it. On a busy machine such a
    // measurement is anything from the time the step took upwards, so this
    // test asserts what holds at any speed and leaves the choices that follow
    // from exact prices to the tests above.
    let model = drafting_model(&[0.97], 16);
    let start = |measured: bool| {
        let config = RuntimeConfig { window_rows: 8, warm_up: true, ..config(true, 4096) };
        runtime_with(&model, config, |e| {
            let e = e.with_step_cost(launches).with_link_cost(Duration::from_micros(300));
            if measured { e.timed_by_the_conductor() } else { e.without_sleeping() }
        })
    };
    let measured = start(true);
    let calibration = snapshot(&measured).calibration.expect("the warm-up measured");
    let sizes: Vec<u32> = calibration.step_ms.iter().map(|(rows, _)| *rows).collect();
    assert_eq!(sizes, (1..=16).collect::<Vec<_>>());
    // A step is never measured shorter than the executor took for it.
    for (rows, ms) in &calibration.step_ms {
        assert!(*ms >= launches_ms(*rows) - 1e-6, "{rows} rows in {ms} ms");
    }
    // A chain is a step that only drafts, and is measured like any step:
    // never shorter than the executor took for its links.
    assert!(
        calibration.chain_ms[0].iter().all(|(links, ms)| *ms >= 0.3 * f64::from(*links) - 1e-6),
        "{:?}",
        calibration.chain_ms
    );
    // Whatever the measured prices make of the windows, the text is the one
    // that exact prices give, and every token is counted.
    let run = alone(&measured, "the same words", Some(120));
    assert_eq!(run, alone(&start(false), "the same words", Some(120)));
    assert_eq!(run.usage.completion_tokens, 120);
    let c = snapshot(&measured).counters;
    assert_eq!(c.tokens, 120, "{c:?}");
    assert!(c.steps <= 121 && c.drafts_accepted <= c.draft_rows, "{c:?}");
}

#[test]
fn a_request_that_asks_for_no_drafts_gets_none_and_says_the_same() {
    let (rt, _) = drafting_runtime(&[0.97], 8, false, None);
    let with = alone(&rt, "the same words", Some(120));
    let drafted = snapshot(&rt).counters.draft_rows;
    assert!(drafted > 0);
    let mut plain = request("the same words", Some(120));
    plain.draft = false;
    let without = run_one(&rt, plain);
    assert_eq!(snapshot(&rt).counters.draft_rows, drafted, "no draft rows for the request");
    assert_eq!(without, with, "the text, and the hash of its tokens, are the same");
    assert_ne!(with.usage.output_hash, 0);
}

#[test]
fn a_window_of_no_rows_is_refused_at_start() {
    let model = model(|_| {});
    let host = HostExecutor::new(model.clone(), model.config().max_rows, 4);
    let config = RuntimeConfig { max_slots: 4, window_rows: 0, ..config(true, 64) };
    let error = Runtime::start(model.clone(), Box::new(host), config).unwrap_err();
    assert!(error.to_string().contains("at least one row"), "{error}");
}

#[test]
fn a_warm_up_step_that_does_not_end_fails_the_start_by_its_watchdog() {
    let model = model(roomy);
    let gate = Gate::new();
    gate.close();
    let config = RuntimeConfig {
        watchdog: Some(Duration::from_secs(1)),
        warm_up: true,
        ..config(true, 4096)
    };
    let host = HostExecutor::new(model.clone(), model.config().max_rows, config.max_slots)
        .with_gate(gate.clone());
    let begun = std::time::Instant::now();
    let error = Runtime::start(model.clone(), Box::new(host), config).unwrap_err();
    assert!(begun.elapsed() < Duration::from_secs(20), "the start waited for the step");
    let error = error.to_string();
    assert!(error.contains("warm-up") && error.contains("watchdog"), "{error}");
    gate.open();
}

#[test]
fn a_step_that_does_not_end_fails_the_engine_by_its_watchdog() {
    use ares_api::Engine;
    let model = model(roomy);
    let gate = Gate::new();
    let config = RuntimeConfig { watchdog: Some(Duration::from_secs(1)), ..config(true, 4096) };
    let rt = runtime_with(&model, config, |e| {
        e.with_gate(gate.clone()).with_delay(Duration::from_micros(200))
    });
    let handle = start(&rt, request("stuck", None)).unwrap();
    handle.wait_for_text(1);
    assert_eq!(rt.failure(), None, "a step that ends is no failure");
    gate.close();
    let begun = std::time::Instant::now();
    while rt.failure().is_none() && begun.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let failure = rt.failure().expect("the watchdog failed the engine");
    assert!(failure.contains("watchdog"), "{failure}");
    // The engine goes without waiting for the step that hangs.
    let dropped = std::time::Instant::now();
    drop(rt);
    assert!(dropped.elapsed() < Duration::from_secs(5));
    gate.open();
    drop(handle);
}
