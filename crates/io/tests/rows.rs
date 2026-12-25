//! Row reads of a table against files written by the GGUF builder.

mod common;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder};
use ares_io::{Class, Error, LayoutError, Reader, RowGather, RowReader, RowTable};
use common::*;
use std::time::Duration;

const ROWS: u64 = 3000;
const ROW_BYTES: usize = 90; // 45 f16 values, as the hashed tables of qwen4exp

fn table_bytes() -> &'static [u8] {
    static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    BYTES.get_or_init(|| (0..ROWS).flat_map(|r| pattern(ROW_BYTES, r + 1)).collect())
}

/// A model with a small tensor in front, so that the table does not start on
/// a block, and the table itself.
fn write_model(dir: &TestDir) -> std::path::PathBuf {
    let b = GgufBuilder::new()
        .str("general.architecture", "testrows")
        .tensor_f32("front.weight", &[7], &[1.0; 7])
        .tensor("table.weight", &[45, ROWS], GgmlType::F16, table_bytes().to_vec());
    dir.file("model.gguf", &b.build())
}

fn gather(
    reader: &Reader,
    rows: &mut RowReader,
    ids: &[u64],
    key_base: u64,
    out: &mut RowGather,
) -> usize {
    rows.start(reader, ids, key_base, Class::Demand, out).unwrap();
    let n_reads = out.keys().count();
    while !out.is_done() {
        let c = reader.wait_any(std::time::Duration::from_secs(20)).expect("a read finishes");
        assert!(rows.accept(reader, out, c).is_none(), "the completion is the gather's");
    }
    out.result().unwrap();
    n_reads
}

fn expect(out: &RowGather, ids: &[u64]) {
    assert_eq!(out.n_rows(), ids.len());
    assert_eq!(out.rows().len(), ids.len() * ROW_BYTES);
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(out.row(i), &table_bytes()[*id as usize * ROW_BYTES..][..ROW_BYTES], "row {id}");
    }
}

#[test]
fn rows_come_back_right_for_duplicate_adjacent_and_far_apart_ids() {
    for setup in setups("rows") {
        for cache_budget in [0usize, 1 << 20] {
            let gguf = Gguf::open(write_model(&setup.dir)).unwrap();
            let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
            report(&format!(
                "rows: {} cache={cache_budget} -> {}",
                setup.name(),
                reader.files()[0].mode
            ));
            let table =
                RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
            assert_eq!((table.row_bytes(), table.n_rows()), (ROW_BYTES, ROWS));
            let mut rows = RowReader::new(&reader, table, cache_budget);
            let mut out = RowGather::new();

            // The same row three times: one read.
            let ids = [17, 17, 17];
            assert_eq!(gather(&reader, &mut rows, &ids, 100, &mut out), 1);
            expect(&out, &ids);

            // Adjacent rows (they share blocks and touch): one read.
            let ids = [100, 101, 102, 103];
            assert_eq!(gather(&reader, &mut rows, &ids, 200, &mut out), 1);
            expect(&out, &ids);

            // Rows far apart, in no order, one of them at the very end and
            // one at the very start of the table.
            let ids = [ROWS - 1, 0, 1500, 745, 1];
            let n_reads = gather(&reader, &mut rows, &ids, 300, &mut out);
            assert!((3..=ids.len()).contains(&n_reads), "{n_reads} reads");
            expect(&out, &ids);

            // Rows across a block boundary, in both directions.
            let ids = [44, 45, 46, 90, 91, 134, 135, 136];
            gather(&reader, &mut rows, &ids, 400, &mut out);
            expect(&out, &ids);

            // Everything in one gather, shuffled, with repeats.
            let mut ids: Vec<u64> = (0..ROWS).chain(0..50).collect();
            let mut state = 0x9E37_79B9_7F4A_7C15u64;
            for i in (1..ids.len()).rev() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ids.swap(i, (state % (i as u64 + 1)) as usize);
            }
            let n_reads = gather(&reader, &mut rows, &ids, 10_000, &mut out);
            // Without a cache the whole table is a couple of long reads; with
            // one, the rows cached by the gathers above split the runs.
            let most = if cache_budget == 0 { 3 } else { 24 };
            assert!(n_reads <= most, "{n_reads} reads for the whole table");
            expect(&out, &ids);

            // Nothing at all.
            assert_eq!(gather(&reader, &mut rows, &[], 20_000, &mut out), 0);
            assert!(out.is_done() && out.rows().is_empty());
        }
    }
}

#[test]
fn the_cache_serves_repeated_rows_without_reading() {
    let setup = &setups("rows-cache")[0];
    let gguf = Gguf::open(write_model(&setup.dir)).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    let mut rows = RowReader::new(&reader, table, 1 << 20);
    let mut out = RowGather::new();

    let ids = [5, 900, 2500, 901];
    gather(&reader, &mut rows, &ids, 0, &mut out);
    expect(&out, &ids);
    let requests = reader.stats().demand.requests;
    assert!(requests >= 3);
    assert_eq!(rows.cache().unwrap().len(), 4);

    // The same rows again, and a mixture of cached and new rows.
    assert_eq!(gather(&reader, &mut rows, &ids, 100, &mut out), 0, "all served from the cache");
    expect(&out, &ids);
    assert_eq!(reader.stats().demand.requests, requests);
    assert!(out.is_done());
    let ids = [900, 1234, 5, 1235];
    let n = gather(&reader, &mut rows, &ids, 200, &mut out);
    assert_eq!(n, 1, "only the two new, adjacent rows are read");
    expect(&out, &ids);
    let stats = rows.cache().unwrap().stats();
    assert_eq!(stats.hits, 4 + 2);
    assert_eq!(stats.evictions, 0);
}

#[test]
fn a_small_cache_evicts_and_still_returns_the_right_rows() {
    let setup = &setups("rows-small-cache")[0];
    let gguf = Gguf::open(write_model(&setup.dir)).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    // Room for 8 rows.
    let mut rows = RowReader::new(&reader, table, 8 * (ROW_BYTES + 25));
    assert_eq!(rows.cache().unwrap().capacity(), 8);
    let mut out = RowGather::new();
    for round in 0..20u64 {
        let ids: Vec<u64> = (0..12).map(|i| (round * 7 + i * 211) % ROWS).collect();
        gather(&reader, &mut rows, &ids, round * 100, &mut out);
        expect(&out, &ids);
    }
    let stats = rows.cache().unwrap().stats();
    assert!(stats.evictions > 0 && rows.cache().unwrap().len() == 8, "{stats:?}");
}

#[test]
fn two_gathers_can_be_in_flight_and_completions_find_their_owner() {
    let setup = &setups("rows-two")[0];
    let gguf = Gguf::open(write_model(&setup.dir)).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    let mut rows = RowReader::new(&reader, table, 0);
    let (mut a, mut b) = (RowGather::new(), RowGather::new());
    let ids_a = [10, 2000, 1000];
    let ids_b = [2999, 3, 1500, 1501];
    rows.start(&reader, &ids_a, 0, Class::Demand, &mut a).unwrap();
    rows.start(&reader, &ids_b, 1000, Class::Prefetch, &mut b).unwrap();
    while !(a.is_done() && b.is_done()) {
        let c = reader.wait_any(std::time::Duration::from_secs(20)).unwrap();
        // Offer the completion to one gather; if it is not theirs, to the other.
        if let Some(c) = rows.accept(&reader, &mut a, c) {
            assert!(rows.accept(&reader, &mut b, c).is_none(), "it is one of the two");
        }
    }
    expect(&a, &ids_a);
    expect(&b, &ids_b);
}

#[test]
fn bad_row_ids_and_failed_reads_are_reported_without_harm() {
    let setup = &setups("rows-bad")[0];
    let gguf = Gguf::open(write_model(&setup.dir)).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    let mut rows = RowReader::new(&reader, table, 1 << 16);
    let mut out = RowGather::new();

    let err = rows.start(&reader, &[1, ROWS], 0, Class::Demand, &mut out).unwrap_err();
    assert!(
        matches!(err, Error::Layout(LayoutError::RowOutOfRange { row: 3000, rows: 3000 })),
        "{err}"
    );
    assert_eq!(reader.stats().demand.requests, 0, "nothing was read for a bad request");

    // The gather is reusable afterwards.
    let ids = [1, 2, 3];
    gather(&reader, &mut rows, &ids, 0, &mut out);
    expect(&out, &ids);

    // A key that is already in use is refused and the reads queued before it
    // are cancelled; the gather can be started again.
    let hold = reader.hold();
    reader.submit(read(&reader, 51, Class::Demand, 0, 10)).unwrap();
    let err =
        rows.start(&reader, &[10, 2000, 1000, 2900], 50, Class::Demand, &mut out).unwrap_err();
    assert!(matches!(err, Error::DuplicateKey(51)), "{err}");
    drop(hold);
    // Every outstanding read comes back, the cancelled ones as such, and none
    // of them is the failed gather's.
    while reader.stats().outstanding > 0 {
        let c = reader.wait_any(std::time::Duration::from_secs(30)).expect("a read finishes");
        assert!(rows.accept(&reader, &mut out, c).is_some(), "the failed gather owns nothing");
    }
    let ids = [10, 2000];
    gather(&reader, &mut rows, &ids, 500, &mut out);
    expect(&out, &ids);
}

/// A table of `rows` rows of 4096 bytes (2048 `f16` values), each in a block of its own or two.
fn write_wide_model(dir: &TestDir, rows: u64) -> (std::path::PathBuf, Vec<u8>) {
    let bytes: Vec<u8> = (0..rows).flat_map(|r| pattern(4096, r + 1)).collect();
    let b = GgufBuilder::new()
        .str("general.architecture", "testrows")
        .tensor_f32("front.weight", &[7], &[1.0; 7])
        .tensor("table.weight", &[2048, rows], GgmlType::F16, bytes.clone());
    (dir.file("model.gguf", &b.build()), bytes)
}

/// Rows read ahead for a prompt that waits (a guess's class) leave half of the window to the
/// gathers that are waited for, and once they are waited for themselves they go as those do.
#[test]
fn a_gather_read_ahead_takes_half_the_window_until_it_is_waited_for() {
    const ROWS_WIDE: u64 = 3000;
    let window = 256 << 10;
    // A row lies in two blocks, a read of 8 KiB.
    let most = window / 8192;
    let setup = &setups("rows-ahead")[0];
    let (path, bytes) = write_wide_model(&setup.dir, ROWS_WIDE);
    let gguf = Gguf::open(path).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    let mut rows = RowReader::new(&reader, table, 0).with_window(window);
    let ids: Vec<u64> = (0..ROWS_WIDE / 3).map(|i| 3 * i).collect();
    let right = |gather: &RowGather, ids: &[u64]| {
        gather.result().unwrap();
        for (i, id) in ids.iter().enumerate() {
            assert!(gather.row(i) == &bytes[*id as usize * 4096..][..4096], "row {id}");
        }
    };
    let (mut ahead, mut now) = (RowGather::new(), RowGather::new());

    let hold = reader.hold();
    rows.start(&reader, &ids, 0, Class::Prefetch, &mut ahead).unwrap();
    let early = reader.stats().outstanding as usize;
    assert!(early > 8 && early <= most / 2, "{early} of {most}");
    // A gather that is waited for finds the other half free.
    rows.start(&reader, &[1, 100, 200, 300], 1 << 20, Class::Demand, &mut now).unwrap();
    assert_eq!(reader.stats().outstanding as usize, early + 4);
    // Waited for: its reads at the reader are promoted, and the rest take the whole window.
    rows.hurry(&reader, &mut ahead).unwrap();
    assert_eq!(reader.stats().promoted as usize, early);
    let hurried = reader.stats().outstanding as usize;
    assert!(hurried > early + 4 && hurried <= most, "{hurried} of {most}");
    drop(hold);
    while !(ahead.is_done() && now.is_done()) {
        let c = reader.wait_any(std::time::Duration::from_secs(20)).unwrap();
        if let Some(c) = rows.accept(&reader, &mut now, c) {
            assert!(rows.accept(&reader, &mut ahead, c).is_none(), "it is one of the two");
        }
        assert!(reader.stats().outstanding as usize <= most);
    }
    right(&ahead, &ids);
    right(&now, &[1, 100, 200, 300]);

    // Hurried when some of it is there already, and when all of it is.
    rows.start(&reader, &ids, 2 << 20, Class::Prefetch, &mut ahead).unwrap();
    for left in (0..ahead.pending()).rev() {
        if left == ids.len() / 2 {
            rows.hurry(&reader, &mut ahead).unwrap();
        }
        let c = reader.wait_any(std::time::Duration::from_secs(20)).unwrap();
        assert!(rows.accept(&reader, &mut ahead, c).is_none());
    }
    rows.hurry(&reader, &mut ahead).unwrap();
    right(&ahead, &ids);
}

/// #343: a gather submitted every read at once, each with a buffer of its own, which the pool
/// then kept. A prompt pass's gather of 524 288 rows held 2 GiB of them outside `--ram`. A
/// gather of many more reads than the window holds keeps no more than the window's buffers at
/// the reader, every row still comes back right, and the pool holds no more than the window.
#[test]
fn a_long_gather_keeps_no_more_than_the_window_of_buffers_at_the_reader() {
    const ROWS_WIDE: u64 = 3000;
    let window = 256 << 10;
    for setup in setups("rows-window") {
        let (path, bytes) = write_wide_model(&setup.dir, ROWS_WIDE);
        let gguf = Gguf::open(path).unwrap();
        let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
        let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
        let mut rows = RowReader::new(&reader, table, 0).with_window(window);
        // Every third row, from the end: no two share a read, nor touch.
        let ids: Vec<u64> = (0..ROWS_WIDE / 3).rev().map(|i| 3 * i).collect();
        let mut out = RowGather::new();
        rows.start(&reader, &ids, 0, Class::Demand, &mut out).unwrap();
        let n_reads = out.keys().count();
        let most = window / 4096 + 1;
        assert!(n_reads > 10 * most, "{n_reads} reads");
        let mut peak = reader.stats().outstanding;
        while !out.is_done() {
            let c = reader.wait_any(Duration::from_secs(20)).expect("a read finishes");
            assert!(rows.accept(&reader, &mut out, c).is_none(), "the completion is the gather's");
            peak = peak.max(reader.stats().outstanding);
        }
        out.result().unwrap();
        report(&format!("rows-window: {}: {n_reads} reads, at most {peak} at once", setup.name()));
        assert!(peak <= most, "{peak} reads at the reader at once, the window holds {most}");
        assert!(rows.bytes_held() <= window + (8 << 10), "the pool holds {}", rows.bytes_held());
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(out.row(i), &bytes[*id as usize * 4096..][..4096], "row {id}");
        }
    }
}

/// A gather nobody waits for any more reads nothing more: what it submitted comes back, then it
/// is done with `Cancelled`, and the next gather reads as before.
#[test]
fn an_abandoned_gather_reads_nothing_more() {
    let setup = &setups("rows-abandon")[0];
    let (path, bytes) = write_wide_model(&setup.dir, 1000);
    let gguf = Gguf::open(path).unwrap();
    let reader = Reader::open_gguf(&gguf, setup.config()).unwrap();
    let table = RowTable::for_reader(&reader, gguf.tensor("table.weight").unwrap()).unwrap();
    let mut rows = RowReader::new(&reader, table, 0).with_window(64 << 10);
    let ids: Vec<u64> = (0..1000).step_by(3).collect();
    let mut out = RowGather::new();
    rows.start(&reader, &ids, 0, Class::Demand, &mut out).unwrap();
    let at_reader = reader.stats().outstanding;
    assert!(at_reader < out.keys().count());
    rows.abandon(&mut out);
    let mut came_back = 0;
    while !out.is_done() {
        let c = reader.wait_any(Duration::from_secs(20)).expect("a read finishes");
        assert!(rows.accept(&reader, &mut out, c).is_none());
        came_back += 1;
    }
    assert_eq!(came_back, at_reader, "only the reads at the reader came back");
    assert_eq!(reader.stats().outstanding, 0);
    assert!(matches!(out.result(), Err(Error::Cancelled)));
    let ids = [999, 3, 500];
    gather(&reader, &mut rows, &ids, 10_000, &mut out);
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(out.row(i), &bytes[*id as usize * 4096..][..4096], "row {id}");
    }
}

#[test]
fn a_tensor_that_is_not_a_table_is_refused() {
    let setup = &setups("rows-3d")[0];
    let b = GgufBuilder::new().tensor(
        "cube.weight",
        &[16, 2, 4],
        GgmlType::F32,
        vec![0; 16 * 2 * 4 * 4],
    );
    let gguf = Gguf::open(setup.dir.file("cube.gguf", &b.build())).unwrap();
    let err = RowTable::new(gguf.tensor("cube.weight").unwrap(), 512).unwrap_err();
    assert!(matches!(err, LayoutError::NotATable { dims: 3, .. }), "{err}");
}
