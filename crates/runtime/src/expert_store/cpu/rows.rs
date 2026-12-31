//! A job of experts that many rows of a wide step use.
//!
//! A [`LayerJob`](super::LayerJob) is made for a decode step: an expert in small tasks, at most
//! eight rows of it at a time, so that every worker takes part in a layer of ten experts. A piece of a
//! prompt asks for hundreds of experts a layer with up to hundreds of rows each. There a
//! [`RowsJob`] gives a worker a whole expert with all its rows: it decodes the matrices once, 64 rows at a time
//! (`panels.rs`), and multiplies them with every row of activations; what it needs beside them stays in
//! its core's own cache. The arithmetic is the decode steps': int8 activations with a scale for
//! 32 values, exact integer sums over 32 values, the hidden values quantized the same way.
//!
//! The experts are taken in the order of their rows, most first, so the last tasks are the
//! smallest and the workers end together. Their outputs are added to the rows' sums in that
//! same order, whoever computed them and whenever they were done: the sums have the same bits in every run.

use std::arch::x86_64::*;
use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use ares_core::Activation;
use ares_cuda::ExpertShape;

use super::panels::{Aligned, Codes, PANEL_ROWS, Panel, PanelKind, Rows};
use super::{CpuError, Features, Scratch, act_bytes, tables};

/// The most rows of an expert a task takes: what a worker holds of them fits its core's own cache.
const TASK_ROWS: usize = 128;
/// The tasks a thread may be ahead of the one whose output is added next: what waits for a slow task
/// is bound by it, [`RowsJob::most_bytes`].
const AHEAD: usize = 2;
/// The fewest rows an expert is cut into, where the job has few experts for its workers.
const LEAST_ROWS: usize = 16;
/// Hidden values that are computed, and multiplied by down, at a time: for few rows down is best
/// read in whole rows, one behind the other in memory; for more than [`SLICED_FROM`] rows the
/// hidden values of a slice have to stay in the core's cache.
const SLICE: usize = 1024;
const WHOLE: usize = 4096;
const SLICED_FROM: usize = 64;

/// One expert of a [`RowsJob`]: where its three matrices are, in the file's bytes, and the rows of
/// the step that use it, with their weights.
#[derive(Clone, Copy, Debug)]
pub struct WideExpert<'a> {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub rows: &'a [(u32, f32)],
    /// As [`CpuExpert::factors`](super::CpuExpert::factors).
    pub factors: [f32; 3],
}

/// A piece of a job: some rows of an expert.
#[derive(Debug)]
struct Task {
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    rows: Vec<(u32, f32)>,
    factors: [f32; 3],
}

/// The outputs that wait for those of the tasks before them.
#[derive(Default)]
struct Outputs {
    /// The task whose output is added next, and whether a thread adds outputs now.
    next: usize,
    adding: bool,
    waiting: Vec<(usize, Vec<f32>)>,
    /// Buffers whose output was added.
    free: Vec<Vec<f32>>,
}

/// Experts of a layer for the rows of a wide step (the module's text).
pub struct RowsJob {
    pair: PanelKind,
    down: PanelKind,
    vnni: bool,
    activation: Activation,
    n_in: usize,
    n_ff: usize,
    n_rows: usize,
    act: *const u8,
    tasks: Vec<Task>,
    outputs: Mutex<Outputs>,
    out: Scratch<f32>,
    /// The tasks whose output has been added, and how many beyond them may be begun.
    added: AtomicUsize,
    ahead: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    created: Instant,
    /// Nanoseconds from `created` to the end of the last task, plus one; 0 while the job runs.
    finished: AtomicU64,
    /// Nanoseconds threads spent in tasks.
    busy: AtomicU64,
}

// SAFETY: the raw pointers are the job's own output, which one thread at a time adds to
// (`Outputs::adding`), and weights and activations that the creator guarantees to stay valid
// and unchanged while the job lives.
unsafe impl Send for RowsJob {}
// SAFETY: as above; the shared state is atomics and a mutex.
unsafe impl Sync for RowsJob {}

impl std::fmt::Debug for RowsJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowsJob")
            .field("rows", &self.n_rows)
            .field("tasks", &self.tasks.len())
            .field("done", &self.done.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// What a worker keeps between tasks.
#[derive(Default)]
struct Bench {
    panel: Panel,
    codes: Aligned<u8>,
    scales: Aligned<f32>,
    code_sums: Aligned<i32>,
    sums: Aligned<f32>,
    gate_sums: Aligned<f32>,
    hidden: Aligned<u8>,
    hidden_scales: Aligned<f32>,
    hidden_sums: Aligned<i32>,
}

thread_local! {
    static BENCH: RefCell<Bench> = RefCell::new(Bench::default());
}

impl RowsJob {
    /// Whether experts of `shape` can be computed so on a CPU with `features`.
    pub fn takes(features: Features, shape: &ExpertShape) -> bool {
        Self::kinds(features, shape).is_some()
    }

    fn kinds(features: Features, shape: &ExpertShape) -> Option<(PanelKind, PanelKind)> {
        let of = |ty| PanelKind::of(ty, features.vnni);
        let whole = shape.n_embd.is_multiple_of(32) && shape.pair_rows().is_multiple_of(32);
        (features.vector && whole).then_some(())?;
        Some((of(shape.gate_ty)?, of(shape.down_ty)?))
    }

    /// A job for `experts` of a layer of `shape` and the `n_rows` rows whose activations are `act`
    /// (as [`LayerJob`](super::LayerJob) reads them), for `workers` threads.
    ///
    /// # Safety
    ///
    /// Every expert's matrices must be whole ones of the shape (in the file's bytes), and they and
    /// `act` must stay valid and unchanged until the job is dropped.
    pub unsafe fn new(
        features: Features,
        shape: &ExpertShape,
        n_rows: usize,
        act: &[u8],
        experts: &[WideExpert<'_>],
        workers: usize,
    ) -> Result<Self, CpuError> {
        let (pair, down) = Self::kinds(features, shape)
            .ok_or(CpuError::Type { what: "many rows", ty: shape.gate_ty })?;
        shape.check().map_err(|e| CpuError::Job(e.to_string()))?;
        let n_in = shape.n_embd as usize;
        if act.len() < act_bytes(n_in, n_rows) {
            return Err(CpuError::Job(format!(
                "{} bytes of activations for {n_rows} rows of {n_in}",
                act.len()
            )));
        }
        let pairs: usize = experts.iter().map(|e| e.rows.len()).sum();
        let most = (pairs / (4 * workers.max(1))).clamp(LEAST_ROWS, TASK_ROWS);
        let mut tasks = Vec::with_capacity(experts.len());
        for expert in experts {
            if expert.rows.is_empty() || expert.rows.iter().any(|(r, _)| *r as usize >= n_rows) {
                return Err(CpuError::Job(format!(
                    "an expert with the rows {:?} in a job of {n_rows} rows",
                    expert.rows
                )));
            }
            // Pieces of nearly one size.
            let pieces = expert.rows.len().div_ceil(most);
            for rows in expert.rows.chunks(expert.rows.len().div_ceil(pieces)) {
                tasks.push(Task {
                    gate: expert.gate,
                    up: expert.up,
                    down: expert.down,
                    rows: rows.to_vec(),
                    factors: expert.factors,
                });
            }
        }
        tasks.sort_by_key(|task| std::cmp::Reverse(task.rows.len()));
        let finished = u64::from(tasks.is_empty());
        Ok(Self {
            pair,
            down,
            vnni: features.vnni,
            activation: shape.form.activation,
            n_in,
            n_ff: shape.n_ff as usize,
            n_rows,
            act: act.as_ptr(),
            tasks,
            outputs: Mutex::default(),
            out: Scratch::new(n_rows * n_in, 0.0),
            added: AtomicUsize::new(0),
            ahead: AHEAD * workers.max(1),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            created: Instant::now(),
            finished: AtomicU64::new(finished),
            busy: AtomicU64::new(0),
        })
    }

    /// The most bytes a job of `n_rows` rows of `n_in` values takes with `workers` threads: the sums of
    /// the rows, and the outputs of the tasks that are computed or wait for those before them.
    pub fn most_bytes(n_in: usize, n_rows: usize, workers: usize) -> usize {
        // Each thread may pass the bound with the task it takes.
        let outputs = (AHEAD + 1) * workers.max(1);
        (n_rows + outputs * TASK_ROWS) * n_in * 4
    }

    /// Whether every task has been claimed.
    pub fn is_claimed(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.tasks.len()
    }

    /// Claims and runs tasks until none is left. Any number of threads may call this at once.
    pub fn work(&self) {
        let mut busy = 0;
        while !self.is_claimed() {
            if self.next.load(Ordering::Relaxed) >= self.added.load(Ordering::Relaxed) + self.ahead
            {
                // The threads that have the tasks before go on, and one of them adds.
                std::thread::yield_now();
                continue;
            }
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(task) = self.tasks.get(index) else { break };
            let start = Instant::now();
            let mut output = self.lock().free.pop().unwrap_or_default();
            output.clear();
            output.resize(task.rows.len() * self.n_in, 0.0);
            // SAFETY: the job was made for a CPU with these features, and the task's matrices and
            // rows are the creator's guarantee.
            BENCH.with_borrow_mut(|bench| unsafe { self.compute(bench, task, &mut output) });
            self.deliver(index, output);
            busy += start.elapsed().as_nanos() as u64;
            // The outputs are all added when the last task to deliver has left `deliver`: whoever
            // adds goes on until none is left that can be.
            if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.tasks.len() {
                let ns = self.created.elapsed().as_nanos() as u64;
                self.finished.store(ns + 1, Ordering::Release);
            }
        }
        if busy > 0 {
            self.busy.fetch_add(busy, Ordering::Relaxed);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Outputs> {
        self.outputs.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The output of task `index` is there: it is added to the rows' sums behind those of the tasks before
    /// it, by this thread or by the one that adds outputs now.
    fn deliver(&self, index: usize, output: Vec<f32>) {
        let mut outputs = self.lock();
        outputs.waiting.push((index, output));
        if outputs.adding {
            return;
        }
        outputs.adding = true;
        loop {
            let next = outputs.next;
            let Some(at) = outputs.waiting.iter().position(|(i, _)| *i == next) else { break };
            let (_, output) = outputs.waiting.swap_remove(at);
            drop(outputs);
            for ((row, weight), values) in
                self.tasks[next].rows.iter().zip(output.chunks_exact(self.n_in))
            {
                let weight = *weight * self.tasks[next].factors[2];
                // SAFETY: the row is one of the job's (`new`), and only the thread that adds
                // writes the sums.
                let sums = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.out.ptr.add(*row as usize * self.n_in),
                        self.n_in,
                    )
                };
                sums.iter_mut().zip(values).for_each(|(sum, v)| *sum += weight * v);
            }
            outputs = self.lock();
            outputs.free.push(output);
            outputs.next += 1;
            self.added.store(outputs.next, Ordering::Relaxed);
        }
        outputs.adding = false;
    }

    /// The outputs of `task`, `n_in` values for each of its rows, into `output` (zeros before).
    ///
    /// # Safety
    ///
    /// The CPU must have what the job was made for ([`RowsJob::takes`]).
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn compute(&self, bench: &mut Bench, task: &Task, output: &mut [f32]) {
        let t = tables::tables();
        let (n, n_in) = (task.rows.len(), self.n_in);
        let codes = bench.codes.room(n * n_in);
        let scales = bench.scales.room(n * n_in / 32);
        let code_sums = bench.code_sums.room(n * n_in / 32);
        let pairs_at = (self.n_rows * n_in).next_multiple_of(16);
        for (r, (row, _)) in task.rows.iter().enumerate() {
            let row = *row as usize;
            // SAFETY: the row's codes and pairs of scale and sum lie in the activations; the
            // buffers hold a row's for each of the task's.
            unsafe {
                let from = self.act.add(row * n_in);
                let pairs = self.act.add(pairs_at + row * n_in / 32 * 8);
                let sign = _mm256_set1_epi8(-128);
                for b in 0..n_in / 32 {
                    let block = _mm256_loadu_si256(from.add(32 * b).cast());
                    let to = codes.add(r * n_in + 32 * b);
                    _mm256_storeu_si256(to.cast(), _mm256_xor_si256(block, sign));
                    let at = r * (n_in / 32) + b;
                    *scales.add(at) = pairs.add(8 * b).cast::<f32>().read_unaligned();
                    *code_sums.add(at) = sum_of(block);
                }
            }
        }
        let act = Rows { codes, scales, sums: code_sums, stride: n_in, n };
        let gated = self.activation.has_gate();
        let sums = bench.sums.room(n * PANEL_ROWS);
        let gate_sums = bench.gate_sums.room(n * PANEL_ROWS);
        let slice = if n > SLICED_FROM { SLICE } else { WHOLE }.min(self.n_ff);
        let hidden = bench.hidden.room(n * slice);
        let hidden_scales = bench.hidden_scales.room(n * slice / 32);
        let hidden_sums = bench.hidden_sums.room(n * slice / 32);
        let pair_bytes = self.pair.row_bytes(n_in);
        let half = if gated { self.n_ff } else { self.n_ff / 2 };
        // Row `j` of up: without a gate its first half lies in the place of gate.
        let up_row = |j: usize| match gated {
            true => task.up.wrapping_add(j * pair_bytes),
            false if j < half => task.gate.wrapping_add(j * pair_bytes),
            false => task.up.wrapping_add((j - half) * pair_bytes),
        };
        let codes_of = if gated { Codes::Offset } else { Codes::Sparse };
        let down_bytes = self.down.row_bytes(self.n_ff);
        for first in (0..self.n_ff).step_by(slice) {
            let width = slice.min(self.n_ff - first);
            for at in (0..width).step_by(PANEL_ROWS) {
                let count = PANEL_ROWS.min(width - at);
                // SAFETY: rows of the matrices, and the buffers' sizes above.
                unsafe {
                    let multiply = |panel: &mut Panel, row: &dyn Fn(usize) -> *const u8, to| {
                        panel.decode(t, self.pair, count, n_in, true, row);
                        std::ptr::write_bytes(to, 0, n * PANEL_ROWS);
                        panel.multiply(self.vnni, Codes::Offset, act, to);
                    };
                    multiply(&mut bench.panel, &|j| up_row(first + at + j), sums);
                    if gated {
                        let row = |j: usize| task.gate.wrapping_add((first + at + j) * pair_bytes);
                        multiply(&mut bench.panel, &row, gate_sums);
                    }
                    for r in 0..n {
                        let up = sums.add(r * PANEL_ROWS);
                        activate(
                            self.activation,
                            [task.factors[0], task.factors[1]],
                            gate_sums.add(r * PANEL_ROWS),
                            up,
                            count,
                        );
                        for b in 0..count / 32 {
                            let place = at / 32 + b;
                            let (scale, sum) = quantize(
                                up.add(32 * b),
                                hidden.add(r * slice + 32 * place),
                                if gated { -128 } else { 0 },
                            );
                            *hidden_scales.add(r * (slice / 32) + place) = scale;
                            *hidden_sums.add(r * (slice / 32) + place) = sum;
                        }
                    }
                }
            }
            let rows =
                Rows { codes: hidden, scales: hidden_scales, sums: hidden_sums, stride: slice, n };
            let skip = self.down.row_bytes(first);
            for at in (0..n_in).step_by(PANEL_ROWS) {
                let count = PANEL_ROWS.min(n_in - at);
                // SAFETY: as above; the output holds `n_in` values for each row.
                unsafe {
                    let row = |j: usize| task.down.wrapping_add((at + j) * down_bytes + skip);
                    bench.panel.decode(t, self.down, count, width, gated, row);
                    std::ptr::write_bytes(sums, 0, n * PANEL_ROWS);
                    bench.panel.multiply(self.vnni, codes_of, rows, sums);
                    for r in 0..n {
                        let part = std::slice::from_raw_parts(sums.add(r * PANEL_ROWS), count);
                        let to = &mut output[r * n_in + at..r * n_in + at + count];
                        to.iter_mut().zip(part).for_each(|(o, p)| *o += *p);
                    }
                }
            }
        }
    }

    /// Whether every task has run.
    pub fn is_done(&self) -> bool {
        self.finished.load(Ordering::Acquire) != 0
    }

    /// When the job was made.
    pub fn created(&self) -> Instant {
        self.created
    }

    /// When the last task ended; `None` while the job runs.
    pub fn ended(&self) -> Option<Instant> {
        match self.finished.load(Ordering::Acquire) {
            0 => None,
            ns => Some(self.created + Duration::from_nanos(ns - 1)),
        }
    }

    /// The time threads spent computing the job's tasks, summed over the threads.
    pub fn busy(&self) -> Duration {
        Duration::from_nanos(self.busy.load(Ordering::Relaxed))
    }

    /// The result: for every row of the step `n_embd` values, the sum over the job's experts the
    /// row picked of weight times expert output. `None` while the job runs.
    pub fn sums(&self) -> Option<&[f32]> {
        // SAFETY: every output has been added, so nobody writes the sums any more.
        self.is_done().then(|| unsafe { std::slice::from_raw_parts(self.out.ptr, self.out.len) })
    }
}

/// The sum of 32 signed codes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn sum_of(codes: __m256i) -> i32 {
    let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), codes);
    let fours = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    let sum = _mm_add_epi32(_mm256_castsi256_si128(fours), _mm256_extracti128_si256::<1>(fours));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum));
    _mm_cvtsi128_si32(sum)
}

/// e to the power of every value, good to two units in the last place between -87 and 88 and held to
/// those ends beyond them: 2 to a whole power times e to a rest of at most half of ln 2, `1 + x + x^2
/// p(x)` with a polynomial fitted at Chebyshev's points.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp(x: __m256) -> __m256 {
    let set = _mm256_set1_ps;
    let x = _mm256_min_ps(_mm256_max_ps(x, set(-87.3)), set(88.3));
    let n = _mm256_floor_ps(_mm256_fmadd_ps(x, set(std::f32::consts::LOG2_E), set(0.5)));
    let x = _mm256_fnmadd_ps(n, set(0.693_359_4), x);
    let x = _mm256_fnmadd_ps(n, set(-2.121_944_4e-4), x);
    let mut y = set(1.989_928e-4);
    for c in [1.393_364_3e-3, 8.333_298e-3, 4.166_646_7e-2, 1.666_666_7e-1, 0.5] {
        y = _mm256_fmadd_ps(y, x, set(c));
    }
    let y = _mm256_add_ps(_mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x), set(1.0));
    let power = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(power)))
}

/// The hyperbolic tangent of values that are not negative: `x + x^3 p(x^2)` with a polynomial fitted as
/// [`exp`]'s below 0.625, and by [`exp`] above.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn tanh(x: __m256) -> __m256 {
    let set = _mm256_set1_ps;
    let z = _mm256_mul_ps(x, x);
    let mut y = set(-6.104_948_5e-3);
    for c in [2.100_364_1e-2, -5.385_25e-2, 1.333_278_3e-1, -3.333_332_8e-1] {
        y = _mm256_fmadd_ps(y, z, set(c));
    }
    let small = _mm256_fmadd_ps(_mm256_mul_ps(y, z), x, x);
    let large = _mm256_div_ps(set(2.0), _mm256_add_ps(exp(_mm256_add_ps(x, x)), set(1.0)));
    let large = _mm256_sub_ps(set(1.0), large);
    _mm256_blendv_ps(large, small, _mm256_cmp_ps::<_CMP_LT_OQ>(x, set(0.625)))
}

/// The hidden values of `count` products (whole registers), in place of those of up:
/// [`Activation::of_pair`] and [`Activation::squared_relu`], with the factors of gate and up.
///
/// # Safety
///
/// `gate` (where the activation has one) and `up` must address `count` values on a 32-byte
/// boundary, a multiple of 8.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn activate(
    activation: Activation,
    [gate_factor, up_factor]: [f32; 2],
    gate: *const f32,
    up: *mut f32,
    count: usize,
) {
    let set = _mm256_set1_ps;
    let bound = set(activation.code().1);
    for i in (0..count).step_by(8) {
        // SAFETY: the caller's guarantee.
        unsafe {
            let u = _mm256_mul_ps(_mm256_load_ps(up.add(i)), set(up_factor));
            let h = if activation.has_gate() {
                let g = _mm256_mul_ps(_mm256_load_ps(gate.add(i)), set(gate_factor));
                let g = _mm256_min_ps(g, bound);
                let low = _mm256_sub_ps(_mm256_setzero_ps(), bound);
                let u = _mm256_max_ps(low, _mm256_min_ps(u, bound));
                let below = exp(_mm256_sub_ps(_mm256_setzero_ps(), g));
                let silu = _mm256_div_ps(g, _mm256_add_ps(set(1.0), below));
                _mm256_mul_ps(silu, u)
            } else {
                let positive = _mm256_cmp_ps::<_CMP_GT_OQ>(u, _mm256_setzero_ps());
                if _mm256_movemask_ps(positive) == 0 {
                    _mm256_setzero_ps()
                } else {
                    let u = _mm256_and_ps(u, positive);
                    let bent = _mm256_mul_ps(bound, tanh(_mm256_div_ps(u, bound)));
                    _mm256_mul_ps(bent, bent)
                }
            };
            _mm256_store_ps(up.add(i), h);
        }
    }
}

/// Quantizes 32 hidden values as [`store_hidden`](super::kernels::store_hidden) does and stores
/// their codes plus `offset` at `codes`; returns their scale and the sum of the codes without it.
///
/// # Safety
///
/// `values` must address 32 values on a 32-byte boundary and `codes` 32 bytes on one.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize(values: *const f32, codes: *mut u8, offset: i8) -> (f32, i32) {
    // SAFETY: the caller's guarantee.
    unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_load_ps(values.add(8 * i)));
        let sign = _mm256_set1_ps(-0.0);
        let mut most = _mm256_setzero_ps();
        for v in v {
            most = _mm256_max_ps(_mm256_andnot_ps(sign, v), most);
        }
        let most = _mm_max_ps(_mm256_castps256_ps128(most), _mm256_extractf128_ps::<1>(most));
        let most = _mm_max_ps(most, _mm_movehl_ps(most, most));
        let most = _mm_cvtss_f32(_mm_max_ss(most, _mm_movehdup_ps(most)));
        let offset = _mm256_set1_epi8(offset);
        if most <= 0.0 {
            _mm256_store_si256(codes.cast(), offset);
            return (0.0, 0);
        }
        let d = most / 127.0;
        let by = _mm256_set1_ps(d);
        // Rounded to the nearest, halves away from zero.
        let whole = v.map(|v| {
            let x = _mm256_div_ps(v, by);
            let half = _mm256_or_ps(_mm256_and_ps(x, sign), _mm256_set1_ps(0.5));
            _mm256_cvttps_epi32(_mm256_add_ps(x, half))
        });
        let low = _mm256_packs_epi32(whole[0], whole[1]);
        let high = _mm256_packs_epi32(whole[2], whole[3]);
        let packed = _mm256_packs_epi16(low, high);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let packed = _mm256_permutevar8x32_epi32(packed, order);
        _mm256_store_si256(codes.cast(), _mm256_xor_si256(packed, offset));
        (d, sum_of(packed))
    }
}

#[cfg(test)]
mod tests {
    use ares_core::GgmlType;
    use ares_cuda::ExpertForm;

    use super::super::test_rig::*;
    use super::super::{CpuExpert, LayerJob, MAX_ROWS, quantize_activations};
    use super::*;

    const TYPES: [GgmlType; 9] = [
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::IQ4_NL,
        GgmlType::MXFP4,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
    ];

    /// A job of three experts, of 150, 7 and 1 of 160 rows, on several threads, against the decode
    /// steps' jobs of the same rows and, for the row that picked the last, exact arithmetic.
    fn check(gate_ty: GgmlType, down_ty: GgmlType, activation: Activation, features: Features) {
        let mut rng = Rng(77 ^ gate_ty as u64);
        // Whole blocks of 256 for the K-quants, and for the others neither whole panels nor whole
        // slices.
        let wide = |ty| matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K);
        let (n_in, n_ff) =
            (if wide(gate_ty) { 256 } else { 160 }, if wide(down_ty) { 1280 } else { 1216 });
        let n_rows = 160u32;
        let shape = ExpertShape {
            n_embd: n_in as u32,
            n_ff,
            n_experts: 16,
            top_k: 2,
            gate_ty,
            down_ty,
            form: ExpertForm { activation, ..ExpertForm::PLAIN },
        };
        let pair = shape.pair_rows() as usize * n_in;
        let experts: Vec<[Vec<u8>; 3]> = (0..3)
            .map(|_| {
                [
                    random_matrix(&mut rng, gate_ty, pair),
                    random_matrix(&mut rng, gate_ty, pair),
                    random_matrix(&mut rng, down_ty, n_in * n_ff as usize),
                ]
            })
            .collect();
        let x: Vec<f32> = (0..n_rows as usize * n_in).map(|_| rng.activation()).collect();
        let act = quantize_activations(&x, n_in);
        let weight = |e: usize, row: u32| 0.25 + 0.05 * e as f32 + 0.001 * row as f32;
        let picks: [Vec<(u32, f32)>; 3] = [
            (0..150).map(|r| (r, weight(0, r))).collect(),
            (0..7).map(|r| (r * 23, weight(1, r * 23))).collect(),
            vec![(159, weight(2, 159))],
        ];
        let wide: Vec<WideExpert<'_>> = experts
            .iter()
            .zip(&picks)
            .map(|(m, rows)| WideExpert {
                gate: m[0].as_ptr(),
                up: m[1].as_ptr(),
                down: m[2].as_ptr(),
                rows,
                factors: [1.0; 3],
            })
            .collect();
        // SAFETY: the matrices are whole and outlive the jobs, as the activations do.
        let job = unsafe { RowsJob::new(features, &shape, n_rows as usize, &act, &wide, 2) };
        let job = job.expect("a job");
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| job.work());
            }
        });
        let sums = job.sums().expect("done");
        let mut turned = 0;
        for row in 0..n_rows {
            let act = quantize_activations(&x[row as usize * n_in..][..n_in], n_in);
            let one: Vec<CpuExpert> = wide
                .iter()
                .filter_map(|e| Some((e, e.rows.iter().find(|(r, _)| *r == row)?.1)))
                .map(|(e, w)| CpuExpert {
                    gate: e.gate,
                    up: e.up,
                    down: e.down,
                    rows: 1,
                    weight: [w; MAX_ROWS],
                    factors: [1.0; 3],
                })
                .collect();
            let got = &sums[row as usize * n_in..][..n_in];
            if one.is_empty() {
                assert!(got.iter().all(|v| *v == 0.0), "row {row} picked nothing");
                continue;
            }
            // SAFETY: as above.
            let narrow = unsafe { LayerJob::new(features, &shape, 1, &act, &one) }.expect("a job");
            narrow.work();
            let of = |v: &[f32]| v.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
            let want = narrow.sums().expect("done");
            if want.iter().all(|v| *v == 0.0) {
                // No product of the row is above zero.
                assert!(got.iter().all(|v| *v == 0.0), "{gate_ty} {down_ty} row {row}");
                continue;
            }
            let far = relative_rms(&of(got), &of(want));
            // The floats of a sum add up in another order, which can turn the rounding of a hidden
            // value: seldom, and by one code.
            assert!(far < 3e-3, "{gate_ty} {down_ty} {activation:?} row {row}: {far:e} from alone");
            turned += u32::from(far > 2e-5);
        }
        assert!(turned < n_rows / 8, "{gate_ty} {down_ty} {activation:?}: {turned} rows differ");
        let xq = dequantized_act(&act, n_in, n_rows as usize);
        let [gate, up, down] =
            [0, 1, 2].map(|m| decoded(if m == 2 { down_ty } else { gate_ty }, &experts[1][m]));
        let row = 23usize;
        let want: Vec<f64> =
            reference(&gate, &up, &down, &xq[row * n_in..][..n_in], activation, true)
                .iter()
                .map(|v| v * f64::from(weight(1, 23)))
                .collect();
        let first =
            [0, 1, 2].map(|m| decoded(if m == 2 { down_ty } else { gate_ty }, &experts[0][m]));
        let other =
            reference(&first[0], &first[1], &first[2], &xq[row * n_in..][..n_in], activation, true);
        let want: Vec<f64> =
            want.iter().zip(&other).map(|(a, b)| a + b * f64::from(weight(0, 23))).collect();
        let got: Vec<f64> = sums[row * n_in..][..n_in].iter().map(|v| f64::from(*v)).collect();
        let far = relative_rms(&got, &want);
        assert!(far < 3e-3, "{gate_ty} {down_ty} {activation:?}: {far:e} from the reference");
    }

    #[test]
    fn many_rows_of_an_expert_give_what_each_gives_alone() {
        let features = Features::detect();
        if !features.vector {
            return;
        }
        let bent = Activation::SquaredRelu { bound: 16.0 };
        for features in [features, features.without_vnni()] {
            for (i, gate) in TYPES.into_iter().enumerate() {
                let down = TYPES[(i + 3) % TYPES.len()];
                for activation in [Activation::PLAIN, Activation::SwiGlu { clamp: Some(0.5) }, bent]
                {
                    let shape = ExpertShape {
                        n_embd: 256,
                        n_ff: 1280,
                        n_experts: 16,
                        top_k: 2,
                        gate_ty: gate,
                        down_ty: down,
                        form: ExpertForm::PLAIN,
                    };
                    if RowsJob::takes(features, &shape) {
                        check(gate, down, activation, features);
                    } else {
                        assert!(!features.vnni, "{gate} {down}");
                    }
                }
            }
            check(GgmlType::MXFP4, GgmlType::MXFP4, bent, features);
        }
    }

    /// While one thread is slow with a task, the others stop a few tasks ahead of it, so the
    /// outputs that wait for it take no more than [`RowsJob::most_bytes`] says; and they go on behind it.
    #[test]
    fn the_outputs_behind_a_slow_task_are_bounded() {
        let features = Features::detect();
        let ty = GgmlType::MXFP4;
        let shape = ExpertShape {
            n_embd: 64,
            n_ff: 128,
            n_experts: 64,
            top_k: 1,
            gate_ty: ty,
            down_ty: ty,
            form: ExpertForm::PLAIN,
        };
        if !RowsJob::takes(features, &shape) {
            return;
        }
        let mut rng = Rng(3);
        let pair = random_matrix(&mut rng, ty, 64 * 128);
        let down = random_matrix(&mut rng, ty, 64 * 128);
        let x: Vec<f32> = (0..64 * 64).map(|_| rng.activation()).collect();
        let act = quantize_activations(&x, 64);
        let rows: Vec<[(u32, f32); 1]> = (0..64).map(|r| [(r, 0.5)]).collect();
        let experts: Vec<WideExpert<'_>> = rows
            .iter()
            .map(|rows| WideExpert {
                gate: pair.as_ptr(),
                up: pair.as_ptr(),
                down: down.as_ptr(),
                rows,
                factors: [1.0; 3],
            })
            .collect();
        // SAFETY: the matrices are whole and outlive the jobs, as the activations do.
        let job = |workers| unsafe { RowsJob::new(features, &shape, 64, &act, &experts, workers) };
        let (free, slow) = (job(1).expect("a job"), job(2).expect("a job"));
        free.work();
        // This thread has the first task and does not come to deliver it.
        assert_eq!(slow.next.fetch_add(1, Ordering::Relaxed), 0);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| slow.work());
            }
            std::thread::sleep(Duration::from_millis(100));
            let waiting = slow.lock().waiting.len();
            let begun = slow.next.load(Ordering::Relaxed);
            // Both threads may pass the bound of 4 by one.
            assert!((1..=5).contains(&waiting) && begun <= 6, "{waiting} wait, {begun} begun");
            let task = &slow.tasks[0];
            let mut output = vec![0.0; 64];
            // SAFETY: `takes` said that the CPU has the features.
            BENCH.with_borrow_mut(|bench| unsafe { slow.compute(bench, task, &mut output) });
            slow.deliver(0, output);
            slow.done.fetch_add(1, Ordering::AcqRel);
        });
        assert_eq!(slow.done.load(Ordering::Acquire), 64);
        // `work` marks the end where it does the last task.
        slow.finished.store(1, Ordering::Release);
        assert_eq!(slow.sums(), free.sums());
    }

    /// The functions of a register against the scalar ones over the range a product can have.
    #[test]
    fn the_activations_of_a_register_are_the_scalar_ones() {
        if !Features::detect().vector {
            return;
        }
        let mut gate = Aligned::<f32>::default();
        let mut up = Aligned::<f32>::default();
        let (gate, up) = (gate.room(64), up.room(64));
        for activation in [
            Activation::PLAIN,
            Activation::SwiGlu { clamp: Some(3.0) },
            Activation::SquaredRelu { bound: 16.0 },
        ] {
            for step in 0..400 {
                let g = |i: usize| (step * 64 + i) as f32 * 0.0117 - 150.0;
                let u = |i: usize| (63 - i) as f32 * 0.37 * (step as f32 / 40.0) - 9.0;
                // SAFETY: 64 values each on a boundary of 64 bytes; the CPU has AVX2 and FMA.
                let got: Vec<f32> = unsafe {
                    for i in 0..64 {
                        gate.add(i).write(g(i));
                        up.add(i).write(u(i));
                    }
                    activate(activation, [1.0, 1.0], gate, up, 64);
                    (0..64).map(|i| up.add(i).read()).collect()
                };
                for (i, got) in got.into_iter().enumerate() {
                    let clamp = activation.code().1;
                    let want = match activation.has_gate() {
                        true => Activation::of_pair(g(i), u(i), clamp),
                        false => Activation::squared_relu(u(i), clamp),
                    };
                    assert!(
                        (got - want).abs() <= 1e-6 * want.abs() + 1e-30,
                        "{activation:?} of {} and {}: {got}, {want}",
                        g(i),
                        u(i)
                    );
                }
            }
        }
    }
}
