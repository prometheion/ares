//! Who of a mixer's workers gets what, and where each writes back: the lists of departures
//! a mixer keeps per layer ([`departure_table`], [`receivers`]) and the regions of its
//! exchange buffer each worker writes into ([`worker_regions`]). The mixer waits for the
//! first regions of its buffer, as many as a list has entries, so a worker's region has to
//! be its place in the list (the placement's tests check it for three devices). On the host
//! route a worker writes its region into the mixer's mailbox, and the mixer relays those
//! regions alone ([`relayed`]): each pair takes its own route.

use ares_gpu::{Departure, Departures};

use super::Ports;
use super::frame::DEPARTURE_LISTS;

/// The lists of a mixer's departures of a layer: the input of the recurrent or attention
/// half, the experts' input, the route record.
pub(in crate::mixture) const LIST_CORE: usize = 0;
pub(in crate::mixture) const LIST_MOE: usize = 1;
pub(in crate::mixture) const LIST_RECORD: usize = 2;

/// The workers that a mixer's list `list` of a layer goes to, as their places among its `n`
/// workers (in the order of the devices), in the list's order: the input of the recurrent
/// half to those that compute a share of it (`core(k)`), the experts' input and the route
/// record to every one.
pub(in crate::mixture) fn receivers(
    n: usize,
    list: usize,
    core: impl Fn(usize) -> bool,
) -> impl Iterator<Item = usize> {
    (0..n).filter(move |k| list != LIST_CORE || core(*k))
}

/// The regions of its mixer's exchange buffer that worker `k` of `n` writes into: per layer
/// of `layers` its place in the list of the recurrent half's input (where its share of that
/// half goes), and its place among all workers (where its experts' output goes).
/// `core(j, i)`: whether worker `j` computes a share of layer `i`'s first half.
pub(in crate::mixture) fn worker_regions(
    n: usize,
    k: usize,
    layers: usize,
    core: impl Fn(usize, usize) -> bool,
) -> (Vec<u32>, u32) {
    let before = |i: usize, list: usize| {
        receivers(n, list, |j| core(j, i)).take_while(|j| *j < k).count() as u32
    };
    ((0..layers).map(|i| before(i, LIST_CORE)).collect(), before(0, LIST_MOE))
}

/// The regions of a mixer's exchange buffer that the workers of list `list` (of `n`, `core(k)`
/// as for [`receivers`]) write on the host route (`host(k)`): bit `at` for the worker at place
/// `at` of the list, whose region that is. They write into the mixer's mailbox, which the
/// mixer's relays carry to its exchange buffer; the others write there themselves, and a relay
/// for them would wait for flags that never come.
pub(in crate::mixture) fn relayed(
    n: usize,
    list: usize,
    core: impl Fn(usize) -> bool,
    host: impl Fn(usize) -> bool,
) -> u64 {
    receivers(n, list, core)
        .enumerate()
        .filter(|(_, k)| host(*k))
        .fold(0, |bits, (at, _)| bits | (1 << at))
}

/// Where the entry at place `at` of list `list` of layer `layer` lies in a mixer's table of
/// departures for `n` workers (a list starts at place 0).
pub(in crate::mixture) fn departure_at(layer: usize, list: usize, n: usize, at: usize) -> u64 {
    ((layer * DEPARTURE_LISTS + list) * n + at) as u64 * Departures::ENTRY_BYTES
}

/// A mixer's table of departures (`len` bytes) to workers with `ports`: per layer of
/// `layers` and list, an entry per worker of [`receivers`] with where its data go and its
/// flags. `core(k, i)` as for [`worker_regions`].
pub(in crate::mixture) fn departure_table(
    ports: &[Ports],
    layers: usize,
    len: usize,
    core: impl Fn(usize, usize) -> bool,
) -> Vec<u8> {
    let n = ports.len();
    let mut table = vec![0u8; len];
    for i in 0..layers {
        for list in 0..DEPARTURE_LISTS {
            for (at, k) in receivers(n, list, |k| core(k, i)).enumerate() {
                let entry = Departures::entry(&departure(&ports[k], i, list));
                let from = departure_at(i, list, n, at) as usize;
                table[from..from + entry.len()].copy_from_slice(&entry);
            }
        }
    }
    table
}

/// Where list `list` of layer `layer` sends a worker with `ports` its data, and the flags it
/// sets there (no token: the table keeps none).
pub(in crate::mixture) fn departure(ports: &Ports, layer: usize, list: usize) -> Departure {
    let (data, flags) = match list {
        LIST_CORE => (ports.m, ports.flags),
        LIST_MOE => (ports.acts.offset(layer as u64 * ports.act_stride), ports.flags),
        _ => (ports.records.offset(layer as u64 * ports.record_stride), ports.record_flag),
    };
    Departure { data, flags, token: 0 }
}
