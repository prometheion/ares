//! The level of the prefix cache that is on SSD.
//!
//! What is written: what leaves RAM, and what is worth keeping when an engine
//! ends. The engines here keep little in RAM (their budget is a few
//! checkpoints), so that what the devices give up reaches the drive soon. An
//! answer that equals the answer of an engine without a cache says that what
//! was written to the store, read back into another engine and restored there
//! was the right state.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};

use ares_runtime::{RuntimeConfig, SsdConfig, SsdGate, SsdLog, SyntheticConfig, SyntheticModel};

use super::*;

/// A model with recurrent state whose device side moves state to the host;
/// `weights` stands for its file in the store's fingerprint.
fn model(weights: u64, configure: impl FnOnce(&mut SyntheticConfig)) -> Arc<SyntheticModel> {
    let mut config = SyntheticConfig::small(Split::Single, 1);
    config.context_length = 2048;
    config.prefix_cache = Some(CHECKPOINT);
    config.durable = Some(weights);
    configure(&mut config);
    Arc::new(SyntheticModel::new(config).unwrap())
}

/// Checkpoints at every second page boundary of a prompt and while
/// generating, `places` of them in RAM, and with a level on SSD the floor of
/// pages.
fn config(pages: u32, places: u64, ssd: Option<SsdConfig>) -> RuntimeConfig {
    RuntimeConfig {
        pages,
        cells_per_page: PAGE,
        max_slots: 8,
        window_rows: 1,
        warm_up: false,
        cache_ram: places * CHECKPOINT + if ssd.is_some() { FLOOR } else { 0 },
        checkpoint_prompt_interval: 2 * PAGE,
        checkpoint_generation_interval: 2 * PAGE,
        ssd,
        ..RuntimeConfig::default()
    }
}

#[test]
fn a_text_resumes_from_ssd_in_another_engine_with_the_same_tokens() {
    let dir = TempDir::new("restart");
    let model = model(1, |_| {});
    let first = text_of(1, 200);

    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let a = e.ask(&first, 20);
    assert_eq!(a.run.text, fresh(&first, 20));
    assert_eq!(a.report.cached_tokens, 0);
    // Nothing is written while the devices hold the text.
    let s = e.written();
    assert_eq!((s.counters.ssd.pages_written, s.counters.ssd.states_written), (0, 0), "{s}");
    assert!(s.ssd_problem.is_none());
    e.consistent();
    // The engine ends: 220 cells are 13 full pages, and the checkpoints at
    // the page boundaries of the prompt that lie deep enough go along, with
    // the tail of the prompt's anchor (192 to 199) and the state at its end,
    // and the tail of the request's end (208 to 218) with its state: its save
    // waited for the next record, which the engine runs alone as it ends
    // (#81; before, the end state was not written).
    drop(e);
    let s = stored(&model, &dir.0);
    assert_eq!(s.store_pages, 15, "{s:?}");
    assert!(s.store_states >= 4, "{s:?}");

    // Another engine, whose devices hold nothing: the second turn of the
    // conversation finds the first on SSD.
    let second = format!("{first}{}{}", a.run.text, text_of(2, 40));
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    assert_eq!(e.snapshot().counters.ssd.store_pages, 15);
    let b = e.ask(&second, 20);
    assert_eq!(b.run.text, fresh(&second, 20));
    let s = e.snapshot();
    // The run ends at the deepest checkpoint, the request's end at 219: the
    // pages before it and its tail come back, the state is restored; nothing
    // is replayed, and the rest is computed (#81: before, the run ended at the
    // anchor's at 199, and the reply's rows were computed again).
    assert_eq!(b.report.cached_tokens, 219, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0, "{:?}", b.report);
    assert_eq!(b.report.computed_rows + b.report.cached_tokens, b.report.prompt_tokens);
    let read = u64::from(b.report.cached_tokens).div_ceil(u64::from(PAGE));
    assert_eq!(read, s.counters.ssd.pages_read, "13 pages and the tail: {s}");
    assert_eq!((s.counters.ssd.states_read, s.counters.checkpoints_restored), (1, 1), "{s}");
    assert_eq!(s.counters.ssd.imports, 1);
    e.consistent();

    // The same prompt again is in the devices now: nothing is read.
    let c = e.ask(&second, 20);
    assert_eq!(c.run.text, b.run.text);
    assert_eq!(e.snapshot().counters.ssd.pages_read, s.counters.ssd.pages_read);
    e.consistent();
}

/// A slow drive (`SsdConfig::before_write`) still gets the whole plan of the stop, newest
/// conversation first, and the next start finds every conversation.
#[test]
fn a_slow_drive_gets_the_stop_plan_whole_and_the_next_start_finds_it() {
    let dir = TempDir::new("slow-stop");
    let model = model(1, |_| {});
    let slow = SsdGate(Arc::new(|| std::thread::sleep(Duration::from_millis(2))));
    let at = SsdConfig { before_write: Some(slow), ..store(&dir.0) };
    let (older, newer) = (text_of(11, 200), text_of(12, 200));
    let e = engine(&model, config(256, 8, Some(at)));
    let first = e.ask(&older, 20);
    let second = e.ask(&newer, 20);
    drop(e);
    // Every conversation of the plan went through the slow drive.
    let s = stored(&model, &dir.0);
    assert!(s.store_pages >= 30, "{s:?}");
    assert!(s.store_states >= 8, "{s:?}");

    // The next start finds both conversations, and the newest resumes from its end.
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let newer_turn = format!("{newer}{}{}", second.run.text, text_of(13, 40));
    let b = e.ask(&newer_turn, 20);
    assert_eq!(b.run.text, fresh(&newer_turn, 20));
    assert!(b.report.cached_tokens >= 219, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0, "{:?}", b.report);
    let older_turn = format!("{older}{}{}", first.run.text, text_of(14, 40));
    let c = e.ask(&older_turn, 20);
    assert_eq!(c.run.text, fresh(&older_turn, 20));
    assert!(c.report.cached_tokens >= 219, "{:?}", c.report);
    assert_eq!(c.report.replayed_rows, 0, "{:?}", c.report);
    e.consistent();
}

/// `Runtime::shutdown` returns while the drive is held, and once the gate opens the late writer
/// has the whole stop plan on the store.
#[test]
fn shutdown_returns_while_the_gate_holds_the_writer_and_the_store_gets_the_plan() {
    let dir = TempDir::new("shutdown-gate");
    let model = model(1, |_| {});
    let shut = Arc::new((Mutex::new(true), Condvar::new()));
    struct Open(Arc<(Mutex<bool>, Condvar)>);
    impl Open {
        fn open(&self) {
            *self.0.0.lock().unwrap() = false;
            self.0.1.notify_all();
        }
    }
    impl Drop for Open {
        fn drop(&mut self) {
            self.open();
        }
    }
    let gate = shut.clone();
    let before_write = SsdGate(Arc::new(move || {
        let (shut, changed) = &*gate;
        drop(changed.wait_while(shut.lock().unwrap(), |shut| *shut).unwrap());
    }));
    let at = SsdConfig {
        before_write: Some(before_write),
        stop_limit: Duration::from_secs(30),
        ..store(&dir.0)
    };
    let e = engine(&model, config(256, 8, Some(at)));
    let first = text_of(201, 200);
    let a = e.ask(&first, 20);
    let open = Open(shut);
    let (done, returned) = mpsc::channel();
    std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            e.rt.shutdown();
            let _ = done.send(());
        });
        match returned.recv_timeout(Duration::from_secs(1)) {
            Ok(()) => {}
            Err(_) => {
                open.open();
                handle.join().unwrap();
                panic!("shutdown waited for the held drive");
            }
        }
        // The gate still holds the writer: shutdown must not have waited for it.
        open.open();
        handle.join().unwrap();
    });
    // The late writer went on after shutdown and wrote the plan: every record is there.
    let s = stored(&model, &dir.0);
    assert_eq!(s.store_pages, 15, "{s:?}");
    assert!(s.store_states >= 4, "{s:?}");
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let second = format!("{first}{}{}", a.run.text, text_of(202, 40));
    let b = e.ask(&second, 20);
    assert_eq!(b.run.text, fresh(&second, 20));
    assert_eq!(b.report.cached_tokens, 219, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0, "{:?}", b.report);
    e.consistent();
}

/// A gate of the writer that can be opened by the test, or never.
struct WriterGate(Arc<(Mutex<usize>, Condvar)>);

impl WriterGate {
    /// Allows `records` records through, then holds the writer.
    fn open_for(records: usize) -> Self {
        Self(Arc::new((Mutex::new(records), Condvar::new())))
    }

    fn gate(&self) -> SsdGate {
        let gate = self.0.clone();
        SsdGate(Arc::new(move || {
            let (left, changed) = &*gate;
            let mut left = left.lock().unwrap();
            while *left == 0 {
                left = changed.wait(left).unwrap();
            }
            *left = left.saturating_sub(1);
        }))
    }

    fn open(&self) {
        let (left, changed) = &*self.0;
        *left.lock().unwrap() = usize::MAX;
        changed.notify_all();
    }

    fn shut(&self) {
        let (left, changed) = &*self.0;
        *left.lock().unwrap() = 0;
        changed.notify_all();
    }
}

impl Drop for WriterGate {
    fn drop(&mut self) {
        self.open();
    }
}

/// A reload of the same store waits for the late writer and then finds every record.
#[test]
fn a_reload_waits_for_its_late_writer_and_finds_everything() {
    let dir = TempDir::new("reload-wait");
    let model = model(1, |_| {});
    let gate = WriterGate::open_for(0);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
    let e = engine(&model, config(256, 8, Some(at)));
    let first = text_of(301, 200);
    let a = e.ask(&first, 20);
    e.rt.shutdown();
    drop(e);

    let second = format!("{first}{}{}", a.run.text, text_of(302, 40));
    let (done, result) = mpsc::channel();
    let (model, dir, asked) = (model.clone(), dir.0.clone(), second.clone());
    let loading = std::thread::spawn(move || {
        let e = engine(&model, config(256, 8, Some(store(&dir))));
        let answer = e.ask(&asked, 20);
        let _ = done.send((answer.run.text, answer.report));
        e.consistent();
    });
    // The store is still locked by its late writer: the reload waits.
    assert!(
        result.recv_timeout(Duration::from_millis(150)).is_err(),
        "the reload did not wait for its late writer"
    );
    gate.open();
    let (text, report) = result.recv_timeout(Duration::from_secs(10)).expect("the reload finished");
    loading.join().unwrap();
    assert_eq!(text, fresh(&second, 20));
    assert_eq!(report.cached_tokens, 219, "{report:?}");
    assert_eq!(report.replayed_rows, 0, "{report:?}");
}

/// A reload cuts a late writer whose drive never opens after the limit, opens its store, and has
/// the newest conversation whole.
#[test]
fn a_reload_cuts_a_late_writer_that_never_opens_and_opens_the_store() {
    let dir = TempDir::new("reload-cut");
    let model = model(1, |_| {});
    // Enough records for the newest of three conversations (about 23) and not all three (about 69).
    let gate = WriterGate::open_for(40);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&dir.0) };
    let e = engine(&model, config(256, 8, Some(at)));
    let mut texts: Vec<String> = (0..3).map(|i| text_of(320 + i, 200)).collect();
    let mut answers = Vec::new();
    for text in &texts {
        answers.push(e.ask(text, 20).run.text);
    }
    for (text, answer) in texts.iter_mut().zip(&answers) {
        *text += answer;
        *text += &text_of(330, 40);
    }
    e.rt.shutdown();
    drop(e);
    // The newest conversation is whole on the store before the writer is cut.
    let newest = texts[2].clone();
    let asked = newest.clone();
    let (model, dir) = (model.clone(), dir.0.clone());
    let (done, result) = mpsc::channel();
    let opening = std::thread::spawn(move || {
        let e = engine(&model, config(256, 8, Some(store(&dir))));
        let s = e.snapshot();
        let answer = e.ask(&asked, 20);
        let _ = done.send((s.counters.ssd.enabled, s.ssd_problem, answer.run.text, answer.report));
        e.consistent();
    });
    let (enabled, problem, text, report) =
        result.recv_timeout(Duration::from_secs(20)).expect("the reload after the cut");
    opening.join().unwrap();
    assert!(enabled, "{problem:?}");
    assert_eq!(text, fresh(&newest, 20));
    assert!(report.cached_tokens >= 219, "{report:?}");
    assert_eq!(report.replayed_rows, 0, "{report:?}");
}

/// When the collect runs out of its time, the newest conversation is whole on the drive.
#[test]
fn with_the_collect_limit_hit_the_newest_conversation_is_whole() {
    let dir = TempDir::new("collect-limit");
    let model = model(1, |_| {});
    let gate = WriterGate::open_for(usize::MAX);
    let at = SsdConfig {
        before_write: Some(gate.gate()),
        stop_limit: Duration::from_secs(20),
        ..store(&dir.0)
    };
    let e = engine(&model, config(256, 8, Some(at)));
    let older = text_of(351, 200);
    let newer = text_of(352, 200);
    let _ = e.ask(&older, 20);
    let second = e.ask(&newer, 20);
    gate.shut();
    let begun = std::time::Instant::now();
    e.rt.shutdown();
    assert!(
        begun.elapsed() < Duration::from_secs(10),
        "the collect took {:.1} s",
        begun.elapsed().as_secs_f64()
    );
    drop(e);
    gate.open();
    let next = format!("{newer}{}{}", second.run.text, text_of(353, 40));
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let b = e.ask(&next, 20);
    assert_eq!(b.run.text, fresh(&next, 20));
    assert_eq!(b.report.cached_tokens, 219, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0, "{:?}", b.report);
    e.consistent();
}

/// Another load waits for the late writers of the process before it starts its engine.
#[test]
fn another_load_waits_for_the_late_writer_before_it_allocates() {
    let first_dir = TempDir::new("another-first");
    let first_model = model(1, |_| {});
    let gate = WriterGate::open_for(0);
    let at = SsdConfig { before_write: Some(gate.gate()), ..store(&first_dir.0) };
    let e = engine(&first_model, config(256, 8, Some(at)));
    let first = text_of(341, 200);
    let _ = e.ask(&first, 20);
    e.rt.shutdown();
    drop(e);

    let (done, started) = mpsc::channel();
    let second = store(&first_dir.0);
    let other = model(2, |_| {});
    let loading = std::thread::spawn(move || {
        let e = engine(&other, config(256, 8, Some(second)));
        let _ = done.send(());
        drop(e);
    });
    assert!(
        started.recv_timeout(Duration::from_millis(150)).is_err(),
        "another engine allocated before the late writer let go"
    );
    gate.open();
    started.recv_timeout(Duration::from_secs(10)).expect("the second engine started");
    loading.join().unwrap();
}

#[test]
fn what_the_devices_gave_up_comes_back_from_ssd() {
    let dir = TempDir::new("evicted");
    let model = model(1, |_| {});
    // A pool of 32 pages: a text of 300 cells and another of 300 do not fit
    // together.
    let e = engine(&model, config(32, 4, Some(store(&dir.0))));
    let (one, two) = (text_of(3, 300), text_of(4, 300));
    let a = e.ask(&one, 10);
    let b = e.ask(&two, 10);
    assert_eq!((a.report.cached_tokens, b.report.cached_tokens), (0, 0));
    let s = e.written();
    assert!(s.counters.cache_pages_evicted > 0, "the second text made room: {s}");
    // RAM keeps its floor of pages; what left the devices beyond that went to
    // the drive, the end of the text first.
    assert!(s.counters.ssd.pages_written > 0, "{s}");
    assert!(s.counters.ssd.pages_written < 19, "{s}");

    // The first text again: its pages are gone from the pool and come back,
    // from the drive (and from RAM, as far as its floor still holds them:
    // that depends on how fast the writer was). Where RAM has them all, only
    // the checkpoint comes from the drive.
    let again = e.ask(&one, 10);
    assert_eq!(again.run.text, a.run.text);
    assert_eq!(again.run.text, fresh(&one, 10));
    let s = e.snapshot();
    assert!(again.report.cached_tokens >= 256, "{:?}", again.report);
    assert!(s.counters.ssd.pages_read + s.counters.ssd.states_read > 0, "{s}");
    assert!(s.counters.ssd.pages_read < 18, "what the pool still held was not read: {s}");
    e.consistent();
    // Nothing is written twice: the full pages of both texts, and the tails
    // with the states at their ends that the places still held, two a text
    // at most (the same text again ends where it ended).
    drop(e);
    let pages = stored(&model, &dir.0).store_pages;
    assert!((2 * 19..=2 * 19 + 4).contains(&pages), "{pages}");
}

#[test]
fn a_spent_write_budget_keeps_what_leaves_the_devices_in_ram_alone() {
    let dir = TempDir::new("budget");
    let model = model(1, |_| {});
    let told: Arc<Mutex<Vec<(bool, String)>>> = Arc::default();
    let sink = told.clone();
    // A page's record is 8 KiB here: the budget is five of them.
    let budget = 5 * (8 << 10);
    let at = SsdConfig {
        write_budget: Some(budget),
        log: Some(SsdLog(Arc::new(move |warn, line| sink.lock().unwrap().push((warn, line))))),
        ..store(&dir.0)
    };
    // As in `what_the_devices_gave_up_comes_back_from_ssd`: the second text makes room.
    let e = engine(&model, config(32, 4, Some(at)));
    let (one, two) = (text_of(3, 300), text_of(4, 300));
    let a = e.ask(&one, 10);
    let b = e.ask(&two, 10);
    assert_eq!((&a.run.text, &b.run.text), (&fresh(&one, 10), &fresh(&two, 10)));
    let s = e.written();
    assert!(s.counters.cache_pages_evicted > 0, "the second text made room: {s}");
    // What was on its way to the writer when the budget ran out went on; nothing after it.
    let ssd = s.counters.ssd;
    assert!(ssd.bytes_written >= budget, "{s}");
    assert!(ssd.bytes_written <= budget + 16 * (8 << 10), "{s}");
    assert!(ssd.writes_over_budget > 0, "{s}");
    assert_eq!(ssd.write_errors, 0, "a record the budget kept back is no error: {s}");
    assert_eq!((ssd.write_budget, ssd.bytes_written_day), (budget, ssd.bytes_written), "{s}");
    let warned: Vec<_> = told.lock().unwrap().iter().filter(|(warn, _)| *warn).cloned().collect();
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].1.contains("budget of 40.0 KiB"), "{warned:?}");

    // The first text again: what RAM and the drive hold of it comes back, the rest is
    // computed, and the answer is the same.
    let again = e.ask(&one, 10);
    assert_eq!(again.run.text, a.run.text);
    e.consistent();
}

#[test]
fn a_drive_that_stands_still_holds_no_request_and_a_restart_finds_the_conversations() {
    let dir = TempDir::new("still");
    let model = model(1, |_| {});
    // The writer stands still at its first record until the test lets it go (#482), and the
    // engine never waits for it: every answer below comes while nothing reaches the drive.
    let shut = Arc::new((Mutex::new(true), Condvar::new()));
    /// Lets the writer go, also when the test fails: the engine's end waits for it.
    struct Open(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Open {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap() = false;
            self.0.1.notify_all();
        }
    }
    let gate = shut.clone();
    let before_write = SsdGate(Arc::new(move || {
        let (shut, changed) = &*gate;
        drop(changed.wait_while(shut.lock().unwrap(), |shut| *shut).unwrap());
    }));
    let told: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = told.clone();
    let at = SsdConfig {
        patience: Duration::ZERO,
        before_write: Some(before_write),
        log: Some(SsdLog(Arc::new(move |_, line| sink.lock().unwrap().push(line)))),
        ..store(&dir.0)
    };
    // Four conversations of four turns each, in turn, in a pool and a RAM that hold neither all
    // of their pages nor all of their checkpoints.
    let e = engine(&model, config(40, 4, Some(at)));
    let open = Open(shut);
    let mut texts: Vec<String> = (0..4).map(|i| text_of(200 + i, 120)).collect();
    for turn in 0..4 {
        for (i, text) in texts.iter_mut().enumerate() {
            let said = e.ask(text, 8).run.text;
            assert_eq!(said, fresh(text, 8), "conversation {i}, turn {turn}");
            *text += &said;
            *text += &text_of(300 + 10 * turn + i as u64, 60);
        }
    }
    let s = e.snapshot();
    let ssd = s.counters.ssd;
    assert_eq!((ssd.pages_written, ssd.states_written), (0, 0), "{s}");
    assert_eq!(ssd.waited_ns, 0, "{s}");
    assert!(ssd.states_behind > 0 && ssd.pages_behind > 0, "{s}");
    assert!(ssd.pending <= 3 + s.counters.ram.pages, "no more than there are buffers: {s}");
    let lines = told.lock().unwrap().clone();
    assert_eq!(lines.iter().filter(|line| line.contains("does not keep up")).count(), 1);
    e.consistent();
    // The drive goes on, and the engine ends: what it kept is written then.
    drop(open);
    drop(e);

    // Another engine finds the conversation used last whole, and what it finds of the others is
    // the right state.
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let last = e.ask(&texts[3], 8);
    assert!(last.report.cached_tokens >= 288, "{:?}", last.report);
    for text in &texts {
        assert_eq!(e.ask(text, 8).run.text, fresh(text, 8));
    }
    e.consistent();
}

#[test]
fn only_an_engine_with_a_drive_runs_the_end_states_record_as_it_ends() {
    // The rows and the state copies of every record the devices run.
    let watched = || {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        let adjust = move |host: HostExecutor| {
            host.with_observer(move |record| {
                log.lock().unwrap().push((record.rows(), record.state_copies()));
            })
        };
        (seen, adjust)
    };
    let model = model(1, |_| {});
    let text = text_of(5, 200);
    // With a drive, the save of the request's end state waits for a record
    // that never comes, and the engine runs one of its copies alone as it ends
    // (#81).
    let dir = TempDir::new("alone");
    let (seen, adjust) = watched();
    let e = engine_with(&model, config(256, 8, Some(store(&dir.0))), adjust);
    e.ask(&text, 20);
    drop(e);
    let last = *seen.lock().unwrap().last().unwrap();
    assert!(last.0 == 0 && last.1 > 0, "rows and state copies of the last record: {last:?}");
    // Without one the drain writes nothing, and the end state stays in a
    // place that goes with the engine: no record runs for it, so a stop (an
    // unload, a swap of models) costs no round trip more.
    let (seen, adjust) = watched();
    let e = engine_with(&model, config(256, 8, None), adjust);
    e.ask(&text, 20);
    let before = seen.lock().unwrap().len();
    drop(e);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), before, "records after the last request: {:?}", &seen[before..]);
}

#[test]
fn a_short_text_is_not_written() {
    let dir = TempDir::new("short");
    let model = model(1, |_| {});
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    // 30 cells of prompt and 10 of reply stay below the 48 of the rule.
    let a = e.ask(&text_of(5, 30), 10);
    assert_eq!(a.run.text, fresh(&text_of(5, 30), 10));
    drop(e);
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let s = e.snapshot();
    assert_eq!((s.counters.ssd.store_pages, s.counters.ssd.store_states), (0, 0), "{s}");
    // A text that grows past the rule is written from its first page.
    let long = text_of(5, 30) + &a.run.text + &text_of(6, 60);
    e.ask(&long, 10);
    e.consistent();
    drop(e);
    let pages = stored(&model, &dir.0).store_pages;
    assert_eq!(
        pages, 8,
        "110 cells are 6 full pages, and the prompt's anchor (96 to 99) and the request's end \
         (96 to 108) tails"
    );
}

#[test]
fn state_of_another_fingerprint_is_never_used_and_makes_room_first() {
    let dir = TempDir::new("fingerprint");
    let prompt = text_of(7, 400);
    let at = |max_bytes| SsdConfig { max_bytes, ..store(&dir.0) };
    let e = engine(&model(1, |_| {}), config(256, 8, Some(at(1 << 30))));
    let a = e.ask(&prompt, 10);
    drop(e);
    let old_bytes = stored(&model(1, |_| {}), &dir.0).store_bytes;
    // The stores are directories; the day's bytes written lie beside them in a file.
    let stores = || {
        std::fs::read_dir(&dir.0).unwrap().filter(|e| e.as_ref().unwrap().path().is_dir()).count()
    };
    assert_eq!(stores(), 1);

    // Other weights, the same text: nothing is taken from the store.
    let other = model(2, |_| {});
    let e = engine(&other, config(256, 8, Some(at(1 << 30))));
    let b = e.ask(&prompt, 10);
    assert_eq!(b.run.text, a.run.text, "the synthetic model's text does not depend on the number");
    assert_eq!(b.report.cached_tokens, 0);
    let s = e.written();
    assert_eq!(s.counters.ssd.pages_read, 0, "{s}");
    e.consistent();
    drop(e);
    assert_eq!(stores(), 2);

    // A limit that holds one store and not two: opening the second removes
    // the first, which nobody has open.
    let e = engine(&other, config(256, 8, Some(at(old_bytes + old_bytes / 2))));
    assert_eq!(stores(), 1);
    let c = e.ask(&prompt, 10);
    assert_eq!(c.run.text, a.run.text);
    assert!(c.report.cached_tokens > 0);
    e.consistent();
}

#[test]
fn the_size_limit_gives_up_the_texts_used_least_recently() {
    let dir = TempDir::new("limit");
    let model = model(1, |_| {});
    // A segment of 160 KiB holds the pages of one text of 300 cells (a page's
    // record is 8 KiB here); the limit holds about three texts with their
    // checkpoints.
    let at = SsdConfig { max_bytes: 700 << 10, segment_bytes: 160 << 10, ..store(&dir.0) };
    let texts: Vec<String> = (0..8).map(|i| text_of(20 + i, 300)).collect();
    let e = engine(&model, config(64, 4, Some(at.clone())));
    // What the pool gives up goes to RAM, and from there to the drive.
    let mut answers = Vec::new();
    for text in &texts {
        answers.push(e.ask(text, 8).run.text);
        e.written();
    }
    let s = e.written();
    assert!(s.counters.ssd.store_bytes <= at.max_bytes, "{s}");
    assert!(s.counters.ssd.store_pages < 8 * 19, "{s}");
    assert_eq!(s.counters.ram.pages_dropped, 0, "{s}");
    drop(e);

    let e = engine(&model, config(64, 4, Some(at)));
    // The newest text is there, the oldest is not: it is computed, and both
    // say what they said.
    let newest = e.ask(&texts[7], 8);
    assert!(newest.report.cached_tokens >= 256, "{:?}", newest.report);
    assert_eq!(newest.run.text, answers[7]);
    let oldest = e.ask(&texts[0], 8);
    assert_eq!(oldest.report.cached_tokens, 0, "{:?}", oldest.report);
    assert_eq!(oldest.run.text, answers[0]);
    e.consistent();
}

/// A drive that runs full: the store lies in a tmpfs of 700 KiB, which the
/// test mounts in a user namespace of its own (it runs itself again in one).
/// The store's own limit (1 GiB) never comes near; the drive's refusals
/// (`ENOSPC`) make it give up its oldest segments and write on. Where user
/// namespaces are not allowed the test says so and passes.
#[test]
fn a_full_drive_gives_up_the_oldest_segments_and_the_store_writes_on() {
    const CHILD: &str = "ARES_TEST_FULL_DRIVE";
    const NAME: &str = "ssd::a_full_drive_gives_up_the_oldest_segments_and_the_store_writes_on";
    let Some(dir) = std::env::var_os(CHILD).map(PathBuf::from) else {
        let dir = TempDir::new("full");
        let script = format!(
            "mount -t tmpfs -o size=700k none '{}' || exit 77; exec \"$0\" --exact {NAME} \
             --test-threads=1",
            dir.0.display()
        );
        let exe = std::env::current_exe().unwrap();
        let run = std::process::Command::new("unshare")
            .args(["--user", "--map-root-user", "--mount", "sh", "-c", &script])
            .arg(exe)
            .env(CHILD, &dir.0)
            .status();
        match run.map(|status| status.code()) {
            Ok(Some(0)) => {}
            Ok(Some(77) | Some(1)) | Err(_) => {
                eprintln!("skipped: no user namespace with a tmpfs of its own here");
            }
            Ok(other) => panic!("the test in its own namespace failed: {other:?}"),
        }
        return;
    };
    let model = model(1, |_| {});
    // Segments of 160 KiB, which hold the pages of one text of 300 cells; the
    // drive holds about three of them, the store's limit far more.
    let at = SsdConfig { segment_bytes: 160 << 10, ..store(&dir) };
    let texts: Vec<String> = (0..8).map(|i| text_of(60 + i, 300)).collect();
    let e = engine(&model, config(64, 4, Some(at.clone())));
    let mut answers = Vec::new();
    for text in &texts {
        let answer = e.ask(text, 8);
        assert_eq!(answer.run.text, fresh(text, 8));
        answers.push(answer.run.text);
        e.written();
    }
    let s = e.written();
    assert!(s.ssd_problem.is_none(), "{s}");
    assert!(s.counters.ssd.store_bytes <= 700 << 10, "{s}");
    // More was written than the drive holds: it made room and wrote on.
    assert!(s.counters.ssd.bytes_written > 700 << 10, "{s}");
    assert_eq!(s.counters.ram.pages_dropped, 0, "{s}");
    e.consistent();
    drop(e);

    // The newest text resumes from the drive in another engine; the oldest
    // was given up and is computed. Both say what they said.
    let e = engine(&model, config(64, 4, Some(at)));
    let newest = e.ask(&texts[7], 8);
    assert!(newest.report.cached_tokens >= 256, "{:?}", newest.report);
    assert_eq!(newest.run.text, answers[7]);
    let oldest = e.ask(&texts[0], 8);
    assert_eq!(oldest.report.cached_tokens, 0, "{:?}", oldest.report);
    assert_eq!(oldest.run.text, answers[0]);
    e.consistent();
}

#[test]
fn damaged_and_missing_files_cost_only_time() {
    use std::os::unix::fs::FileExt;
    let dir = TempDir::new("damage");
    let model = model(1, |_| {});
    let (one, two) = (text_of(40, 500), text_of(41, 500));
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let b = e.ask(&two, 10);
    let a = e.ask(&one, 10);
    // The engine ends: the text of the newest request is written first, from
    // its first page on.
    drop(e);

    // The store's directory; the day's bytes written lie beside it in a file.
    let fingerprint = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_dir())
        .unwrap();
    let mut pages: Vec<PathBuf> = std::fs::read_dir(&fingerprint)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "pages"))
        .collect();
    pages.sort();
    assert!(pages.len() >= 4, "{pages:?}");
    // A flipped bit in the fourth page of the first segment, and the last
    // segment gone.
    let file = std::fs::OpenOptions::new().read(true).write(true).open(&pages[0]).unwrap();
    let at = 3 * 8192 + 4096 + 100;
    let mut byte = [0u8; 1];
    file.read_exact_at(&mut byte, at).unwrap();
    file.write_all_at(&[byte[0] ^ 0x10], at).unwrap();
    drop(file);
    std::fs::remove_file(pages.last().unwrap()).unwrap();

    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let again = e.ask(&one, 10);
    assert_eq!(again.run.text, a.run.text);
    // The run was cut at the damaged page: what came before it is used.
    assert!(again.report.cached_tokens < 4 * PAGE, "{:?}", again.report);
    let s = e.snapshot();
    assert_eq!(s.counters.ssd.imports_cut, 1, "{s}");
    assert_eq!(e.ask(&two, 10).run.text, b.run.text);
    e.consistent();

    // The directory vanishes while the engine runs: it keeps serving, and
    // what it computes from then on is written to a new one.
    std::fs::remove_dir_all(&dir.0).unwrap();
    let three = text_of(42, 600);
    let c = e.ask(&three, 10);
    assert_eq!(c.run.text, fresh(&three, 10));
    let four = text_of(43, 600);
    let d = e.ask(&four, 10);
    assert_eq!(d.run.text, fresh(&four, 10));
    e.consistent();
    drop(e);
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let s = e.snapshot();
    assert!(s.ssd_problem.is_none() && s.counters.ssd.enabled, "{s}");
    let d2 = e.ask(&four, 10);
    assert_eq!(d2.run.text, d.run.text);
    e.consistent();
}

#[test]
fn one_place_for_checkpoints_is_enough() {
    let dir = TempDir::new("one-place");
    let model = model(1, |_| {});
    let first = text_of(50, 330);
    let e = engine(&model, config(256, 1, Some(store(&dir.0))));
    let a = e.ask(&first, 30);
    let s = e.written();
    // Every checkpoint went through the one place, and to the drive as the
    // next one took the place over.
    assert!(s.counters.ssd.states_written >= 8, "{s}");
    assert_eq!(s.counters.ssd.states_skipped, 0, "{s}");
    assert_eq!(s.counters.ssd.pages_written, 0, "the devices hold the pages: {s}");
    drop(e);

    let second = format!("{first}{}{}", a.run.text, text_of(51, 20));
    let e = engine(&model, config(256, 1, Some(store(&dir.0))));
    let b = e.ask(&second, 20);
    assert_eq!(b.run.text, fresh(&second, 20));
    assert!(b.report.cached_tokens >= 352, "{:?}", b.report);
    assert_eq!(b.report.replayed_rows, 0);
    e.consistent();
}

#[test]
fn an_earlier_turn_asked_again_takes_its_checkpoint_back_from_the_drive() {
    let dir = TempDir::new("asked-again");
    let model = model(1, |_| {});
    // Three turns of a conversation through one place: each later checkpoint
    // takes the place over, and the ones it leaves behind go to the drive,
    // the first turn's too, whose text alone is shorter than the drive's
    // least but which the later turns go on from.
    let e = engine(&model, config(256, 1, Some(store(&dir.0))));
    let first = text_of(70, 30);
    let a = e.ask(&first, 8);
    let second = format!("{first}{}{}", a.run.text, text_of(71, 200));
    let b = e.ask(&second, 8);
    let third = format!("{second}{}{}", b.run.text, text_of(72, 40));
    e.ask(&third, 8);
    let before = e.written();
    assert_eq!(before.counters.ssd.pages_written, 0, "the devices hold the pages: {before}");
    assert!(before.counters.ssd.states_written >= 2, "{before}");

    // The client asks the first two turns again (#90). The devices hold their
    // pages, the index lost their checkpoints, and the drive gives them back
    // alone: nothing is replayed but the rows after the checkpoint.
    for (prompt, answer) in [(&first, &a), (&second, &b)] {
        let again = e.ask(prompt, 8);
        assert_eq!(again.run.text, answer.run.text);
        let report = again.report;
        assert!(report.cached_tokens + PAGE > report.prompt_tokens, "{report:?}");
        assert!(report.replayed_rows < PAGE, "{report:?}");
    }
    // Read, or taken from the buffer the last one written still lies in
    // (review 2 of #90).
    let s = e.snapshot();
    let back = |c: &SsdCounters| c.states_read + c.states_kept;
    assert_eq!(back(&s.counters.ssd) - back(&before.counters.ssd), 2, "{s}");
    assert_eq!(s.counters.ssd.pages_read, 0, "{s}");
    e.consistent();
}

#[test]
fn with_one_place_a_turn_that_keeps_the_reply_resumes_at_its_end() {
    let dir = TempDir::new("keeps-reply");
    let model = model(1, |_| {});
    // One place: the anchor inside the first turn's prompt goes to the drive
    // when the end state takes the place, and the next turn, which sends the
    // reply back whole (an agent after a tool call), resumes at the end (#90).
    let e = engine(&model, config(256, 1, Some(store(&dir.0))));
    let first = text_of(80, 150);
    let a = e.ask(&first, 8);
    let second = format!("{first}{}{}", a.run.text, text_of(81, 40));
    let b = e.ask(&second, 8);
    assert_eq!(b.run.text, fresh(&second, 8));
    assert!(b.report.replayed_rows < 8, "{:?}", b.report);

    // A turn that parts inside the reply resumes at the first turn's last
    // checkpoint inside its prompt (at 128 of 150), from the drive or from
    // the buffer it was written from.
    let back = |e: &Rig| {
        let c = e.snapshot().counters.ssd;
        c.states_read + c.states_kept
    };
    let read = back(&e);
    let other = format!("{first}{}", text_of(82, 40));
    let c = e.ask(&other, 8);
    assert_eq!(c.run.text, fresh(&other, 8));
    assert_eq!(c.report.replayed_rows, 22, "{:?}", c.report);
    assert_eq!(back(&e), read + 1);
    e.consistent();
}

#[test]
fn a_short_text_s_checkpoint_is_written_once_the_next_turn_makes_the_text_long() {
    let dir = TempDir::new("short-anchor");
    let model = model(1, |_| {});
    // A drive whose least text is 200 cells: the first turn's checkpoint at 96 of 150, the last one
    // a spacing before its end, is not worth writing until the second turn makes the text long (#90: the first turn of an agent's
    // conversation is shorter than the drive's least text). The floor's two places (#198) keep it
    // while the second turn, which resumed from it, is the newest; the third turn, another text,
    // takes the floor, and the checkpoint leaves its place for the drive. The turn that parts inside
    // the first reply gets it back, from the buffer it was written from or from the drive: it
    // leaves before the second turn's own anchor (#491), whose write may take the buffer.
    let at = SsdConfig { min_cells: 200, ..store(&dir.0) };
    let e = engine(&model, config(256, 1, Some(at)));
    let first = text_of(100, 150);
    e.ask(&first, 8);
    e.ask(&format!("{first}{}", text_of(102, 100)), 8);
    // Another text: the records of its steps carry out what went.
    e.ask(&text_of(101, 30), 8);
    let s = e.written();
    assert_eq!(s.counters.ssd.pages_written, 0, "{s}");
    assert!(s.counters.ssd.states_written >= 1, "{s}");
    let other = format!("{first}{}", text_of(103, 40));
    let c = e.ask(&other, 8);
    assert_eq!(c.run.text, fresh(&other, 8));
    assert_eq!(c.report.replayed_rows, 150 - 96, "{:?}", c.report);
    let back = e.snapshot().counters.ssd;
    let came = |c: &SsdCounters| c.states_kept + c.states_read;
    assert_eq!(came(&back), came(&s.counters.ssd) + 1, "it came back once: {back:?}");
    e.consistent();

    // Short conversations alone write nothing, as before #90: until review 2
    // of #90 every one cost a write (Flash-Next's warm-up at load too).
    let dir = TempDir::new("short-alone");
    let at = SsdConfig { min_cells: 200, ..store(&dir.0) };
    let e = engine(&model, config(256, 1, Some(at)));
    for i in 0..3 {
        e.ask(&text_of(110 + i, 150), 8);
    }
    let s = e.written();
    assert_eq!(s.counters.ssd.states_written, 0, "{s}");
    e.consistent();
}

#[test]
fn with_one_place_a_turn_asked_again_resumes_at_its_anchor_inside_the_step_that_restored() {
    let dir = TempDir::new("inner-anchor");
    // A model that reads a prompt in one wide step and saves inside it, as
    // Flash-Next does.
    let shape = |c: &mut SyntheticConfig| {
        c.max_rows = 256;
        c.own_rows = 16;
        c.inner_saves = true;
    };
    let model = model(1, shape);
    // One place. The second turn's one wide step restores the first's end
    // state from it, and its anchor inside the step's rows takes the same place
    // after the restore has read it; it goes to the drive when the second's
    // end state takes the place. The second turn asked again resumes there
    // (#90: the anchor was never saved, and the turn asked again replayed
    // every row from the first turn's end).
    let e = engine(&model, config(256, 1, Some(store(&dir.0))));
    // Less than a page with the reply: no checkpoint but the end state's.
    let first = text_of(90, 6);
    let a = e.ask(&first, 6);
    let second = format!("{first}{}{}", a.run.text, text_of(91, 150));
    let b = e.ask(&second, 8);
    assert_eq!(b.run.text, fresh_run(shape, &second, 8).text);
    let again = e.ask(&second, 8);
    assert_eq!(again.run.text, b.run.text);
    assert!(again.report.replayed_rows < PAGE, "{:?}", again.report);
    e.consistent();
}

#[test]
fn pages_that_settle_late_are_written_in_the_form_they_have() {
    let dir = TempDir::new("settle");
    // The model says its last 40 cells have not reached the form they keep.
    let model = model(1, |c| c.settle_cells = 40);
    let first = text_of(60, 200);
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let a = e.ask(&first, 20);
    drop(e);
    let pages = stored(&model, &dir.0).store_pages;
    assert_eq!(pages, 15, "the end writes them all, the tail of the anchor and the request's end");
    let second = format!("{first}{}{}", a.run.text, text_of(61, 40));
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let b = e.ask(&second, 20);
    assert_eq!(b.run.text, fresh(&second, 20));
    assert!(b.report.cached_tokens >= 192, "{:?}", b.report);
    e.consistent();
}

#[test]
fn a_store_that_the_engine_before_holds_a_moment_longer_is_waited_for() {
    // The engine before lets the store go 300 ms after the next one starts
    // (an unload and a load, a lock that a forked process holds until it
    // runs its program): the next one waits and has its level on SSD.
    let dir = TempDir::new("moment");
    let model = model(1, |_| {});
    let before = engine(&model, config(256, 8, Some(store(&dir.0))));
    let gone = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        drop(before);
    });
    let next = engine(&model, config(256, 8, Some(store(&dir.0))));
    gone.join().unwrap();
    let s = next.snapshot();
    assert!(s.counters.ssd.enabled, "{:?}", s.ssd_problem);
    let prompt = text_of(71, 100);
    assert_eq!(next.ask(&prompt, 10).run.text, fresh(&prompt, 10));
    next.consistent();
}

#[test]
fn a_second_engine_on_the_same_store_serves_without_it() {
    let dir = TempDir::new("two");
    let model = model(1, |_| {});
    let prompt = text_of(70, 200);
    let first = engine(&model, config(256, 8, Some(store(&dir.0))));
    let second = engine(&model, config(256, 8, Some(store(&dir.0))));
    let s = second.snapshot();
    assert!(!s.counters.ssd.enabled);
    assert!(s.ssd_problem.as_deref().is_some_and(|why| why.contains("in use")), "{s}");
    assert_eq!(second.ask(&prompt, 10).run.text, first.ask(&prompt, 10).run.text);
    // A model whose devices move no state says so, too.
    let plain = self::model(1, |c| c.durable = None);
    let third = engine(&plain, config(256, 8, Some(store(&dir.0))));
    assert!(third.snapshot().ssd_problem.is_some());
    assert_eq!(third.ask(&prompt, 10).run.text, fresh(&prompt, 10));
}

#[test]
fn requests_that_share_a_run_from_ssd_wait_for_it_together() {
    let dir = TempDir::new("together");
    let model = model(1, |_| {});
    let base = text_of(80, 600);
    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let a = e.ask(&base, 10);
    drop(e);

    let e = engine(&model, config(256, 8, Some(store(&dir.0))));
    let prompts: Vec<String> =
        (0..4).map(|i| format!("{base}{}{}", a.run.text, text_of(90 + i, 20))).collect();
    let handles: Vec<Handle> =
        prompts.iter().map(|p| start(&e.rt, request(p, Some(10))).unwrap()).collect();
    for (handle, prompt) in handles.into_iter().zip(&prompts) {
        let run = handle.finish();
        assert_eq!(run.text, fresh(prompt, 10));
        assert!(run.usage.cached_prompt_tokens >= 592, "{:?}", run.usage);
    }
    let s = e.snapshot();
    assert_eq!(s.counters.ssd.imports, 1, "one run serves all four: {s}");
    // 38 pages and the tail of the request's end (608).
    assert_eq!(s.counters.ssd.pages_read, 39, "{s}");
    e.consistent();
}

/// A run that comes back from the drive for a request that waits held its pages of the pool, and
/// the request that ran, which found no other, was ended in the middle of its reply as one that
/// fills the pool alone (found by `histories`, seed 780).
#[test]
fn a_run_from_the_drive_gives_way_to_the_request_that_runs() {
    let dir = TempDir::new("gives_way");
    let model = model(7, |_| {});
    // 41 pages of the pool's 64.
    let long = text_of(1, 640);
    let e = engine(&model, config(64, 8, Some(store(&dir.0))));
    let first = e.ask(&long, 10);
    drop(e);

    // The drive reads 24 pages of the run, and the others once the running request has ended.
    let (reads, ended) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
    let gate = {
        let ended = ended.clone();
        SsdGate(Arc::new(move || {
            let late = reads.fetch_add(1, Ordering::SeqCst) >= 24;
            while late && !ended.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }))
    };
    let ssd = SsdConfig { before_read: Some(gate), ..store(&dir.0) };
    // Steps slow enough for the drive to come between them.
    let e = engine_with(&model, config(64, 8, Some(ssd)), |host| {
        host.with_observer(|_| std::thread::sleep(Duration::from_micros(200)))
    });
    // 13 pages, and 45 with its reply.
    let runs = text_of(2, 200);
    let running = start(&e.rt, request(&runs, Some(520))).expect("accepted");
    wait_until("the other request runs", &e.rt, |all| !all.is_empty());
    let second = format!("{long}{}{}", first.run.text, text_of(3, 30));
    let waits = start(&e.rt, request(&second, Some(10))).expect("accepted");
    let running = running.finish();
    ended.store(true, Ordering::SeqCst);
    assert_eq!(running.text, fresh(&runs, 520));
    assert_eq!(waits.finish().text, fresh(&second, 10));
    let s = e.snapshot();
    assert_eq!(s.counters.requests_exhausted, 0, "{s}");
    assert!(s.counters.ssd.imports_cut > 0, "the run had room beside the reply: {s}");
    e.consistent();
}
