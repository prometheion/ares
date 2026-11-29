//! `qwen35_run --quality`: what a build's logits are worth, against the
//! output of another run of the same model (GitHub issue #108,
//! `docs/dev/experiments/merge-bits.md`).
//!
//! A run writes, for every row of every text, the 20 most probable tokens with
//! their log-probabilities, the pick and the log-likelihood of the text's next
//! token. A run `--against` the output of another one also names that run's
//! 20 tokens in each of its rows, so it gets its own logits of exactly those,
//! and the divergence of the two distributions over the partition {those 20
//! tokens, the rest} is exact. (That is a lower bound of the divergence over
//! the whole vocabulary, and a tight one when the 20 tokens hold nearly all of
//! the mass.) Such a run also writes each row's divergence and margin
//! (`<name>.against`, two f32 a row: the KL, and the reference's margin where
//! the picks differ: NaN where they agree, infinity where our pick is not
//! among the reference's 20), for the spread of a mean over the rows.

use std::path::Path;

use ares_model::qwen35::device::{Rows, Scoring, Session, Wanted};
use ares_tokenizer::EncodeOptions;

use super::Args;

/// The tokens a row reports.
const TOP: usize = 20;

/// Two logits closer than this are a near tie.
const NEAR_TIE: f32 = 0.25;

/// What a run kept of one row: of a text, or of a step of greedy generation.
#[derive(Clone, Debug)]
struct Row {
    /// The text's next token (generation: the pick).
    target: u32,
    pick: u32,
    /// The log of the softmax's denominator: a logit less this is a
    /// log-probability.
    logz: f32,
    /// The negative log-likelihood of `target`; NaN for a row without one.
    nll: f32,
    top: [(u32, f32); TOP],
}

const WORDS: usize = 4 + 2 * TOP;

fn write_rows(path: &Path, rows: &[Row]) {
    let mut bytes = Vec::with_capacity(rows.len() * WORDS * 4);
    for row in rows {
        for word in [row.target, row.pick, row.logz.to_bits(), row.nll.to_bits()] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for (token, _) in &row.top {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        for (_, logprob) in &row.top {
            bytes.extend_from_slice(&logprob.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn read_rows(path: &Path) -> Vec<Row> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    words
        .as_chunks::<WORDS>()
        .0
        .iter()
        .map(|w| {
            let mut top = [(0u32, f32::NEG_INFINITY); TOP];
            for (c, entry) in top.iter_mut().enumerate() {
                *entry = (w[4 + c], f32::from_bits(w[4 + TOP + c]));
            }
            Row {
                target: w[0],
                pick: w[1],
                logz: f32::from_bits(w[2]),
                nll: f32::from_bits(w[3]),
                top,
            }
        })
        .collect()
}

/// A row as a step brought it back: its pick, its log-probabilities and the
/// logits it named (`target`, then the reference's tokens).
fn row_of(
    pick: ares_runtime::Pick,
    logprobs: &ares_sampler::LogprobOut,
    scores: &[f32],
    has_target: bool,
    target: u32,
) -> Row {
    let logz = pick.logit - logprobs.chosen;
    let mut top = [(u32::MAX, f32::NEG_INFINITY); TOP];
    for (c, entry) in top.iter_mut().enumerate().take(logprobs.n as usize) {
        *entry = (logprobs.token[c], logprobs.logprob[c]);
    }
    let nll = if has_target { logz - scores[0] } else { f32::NAN };
    Row { target, pick: pick.token, logz, nll, top }
}

/// The comparison of one run's rows with a reference's.
#[derive(Default)]
struct Against {
    kl: Vec<f64>,
    agree: usize,
    /// The reference's margins where the picks differ (`None`: the other pick
    /// is not among the reference's 20 tokens).
    flips: Vec<Option<f32>>,
    nll: (f64, f64, usize),
}

impl Against {
    /// Adds one row: `ours` with the logits of the reference's tokens. Returns
    /// the row's KL and margin as `<name>.against` keeps them.
    fn add(&mut self, ours: &Row, logits: &[f32], reference: &Row) -> [f32; 2] {
        let (mut kl, mut p_rest, mut q_rest) = (0.0f64, 1.0f64, 1.0f64);
        for ((_, lp), logit) in reference.top.iter().zip(logits) {
            if !lp.is_finite() {
                continue;
            }
            let (lp, lq) = (f64::from(*lp), f64::from(*logit) - f64::from(ours.logz));
            let p = lp.exp();
            kl += p * (lp - lq);
            p_rest -= p;
            q_rest -= lq.exp();
        }
        if p_rest > 1e-9 {
            kl += p_rest * (p_rest / q_rest.max(1e-12)).ln();
        }
        self.kl.push(kl.max(0.0));
        let mut margin = f32::NAN;
        if ours.pick == reference.pick {
            self.agree += 1;
        } else {
            let theirs = reference.top.iter().find(|(t, _)| *t == ours.pick).map(|(_, lp)| *lp);
            let flip = theirs.map(|lp| reference.top[0].1 - lp);
            margin = flip.unwrap_or(f32::INFINITY);
            self.flips.push(flip);
        }
        if ours.nll.is_finite() && reference.nll.is_finite() {
            self.nll.0 += f64::from(ours.nll);
            self.nll.1 += f64::from(reference.nll);
            self.nll.2 += 1;
        }
        [kl.max(0.0) as f32, margin]
    }

    fn report(&self, what: &str) {
        let n = self.kl.len();
        if n == 0 {
            return;
        }
        let mut sorted = self.kl.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| sorted[((n as f64 * q) as usize).min(n - 1)];
        let mean = self.kl.iter().sum::<f64>() / n as f64;
        let wide = self.flips.iter().filter(|m| m.is_none_or(|m| m >= NEAR_TIE)).count();
        let widest = self.flips.iter().map(|m| m.unwrap_or(f32::INFINITY)).fold(0.0f32, f32::max);
        let (ours, theirs, rows) = self.nll;
        let (ours, theirs) = (ours / rows.max(1) as f64, theirs / rows.max(1) as f64);
        println!(
            "RES quality {what}: {n} rows, KL mean {mean:.3e} median {:.3e} p99 {:.3e} p99.9 {:.3e} max {:.3e}; top-1 {}/{n} ({:.3} %); flips {}, not near ties {wide}, widest margin {widest:.3}; NLL {ours:.5} against {theirs:.5} ({:+.5}, ppl {:.4} against {:.4})",
            at(0.5),
            at(0.99),
            at(0.999),
            sorted[n - 1],
            self.agree,
            100.0 * self.agree as f64 / n as f64,
            self.flips.len(),
            ours - theirs,
            ours.exp(),
            theirs.exp(),
        );
    }
}

/// Which rows of a chat predict a token of the assistant's turns: from the
/// first token after `<|im_start|>assistant` to its `<|im_end|>`.
fn assistant_rows(ids: &[u32], encode: &dyn Fn(&str) -> Vec<u32>) -> Vec<bool> {
    let start = encode("<|im_start|>assistant");
    let end = encode("<|im_end|>");
    let mut rows = vec![false; ids.len()];
    let (mut inside, mut j) = (false, 0);
    while j < ids.len() {
        if !inside && ids[j..].starts_with(&start) {
            inside = true;
            j += start.len();
            continue;
        }
        if inside {
            // Row j - 1 predicts token j.
            rows[j - 1] = true;
            if ids[j..].starts_with(&end) {
                inside = false;
            }
        }
        j += 1;
    }
    rows
}

/// The files of `dir` that end in `extension`, by name.
fn files(dir: &Path, extension: &str) -> Vec<std::path::PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("a directory entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == extension))
        .collect();
    found.sort();
    found
}

pub fn run(session: &mut Session, dir: &Path, out: &Path, against: Option<&Path>, args: &Args) {
    std::fs::create_dir_all(out).expect("the output directory");
    let model = session.model().clone();
    let tokenizer = model.tokenizer();
    let encode = |path: &Path| {
        let text = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        tokenizer.encode(&text, EncodeOptions { add_special: true, parse_special: true })
    };
    let encode_special = |text: &str| {
        tokenizer.encode(text.as_bytes(), EncodeOptions { add_special: false, parse_special: true })
    };
    let chunk = args.quality_rows as usize;
    let mut all = Against::default();

    for path in files(dir, "txt") {
        let name = path.file_stem().expect("a name").to_string_lossy().into_owned();
        let ids = encode(&path);
        let reference = against.map(|d| read_rows(&d.join(format!("{name}.rows"))));
        if let Some(r) = &reference {
            assert_eq!(r.len(), ids.len(), "{name}: the reference has other rows");
        }
        let begun = std::time::Instant::now();
        let mut rows = Vec::with_capacity(ids.len());
        let mut logits = Vec::with_capacity(ids.len());
        let mut at = 0;
        while at < ids.len() {
            let n = chunk.min(ids.len() - at);
            let mut scores = Vec::new();
            for i in 0..n {
                scores.push((i as u32, ids.get(at + i + 1).copied().unwrap_or(0)));
                if let Some(r) = &reference {
                    // A token the reference did not report is asked as token 0,
                    // and its log-probability (-inf) leaves it out.
                    let token = |t: u32| if t == u32::MAX { 0 } else { t };
                    scores.extend(r[at + i].top.iter().map(|(t, _)| (i as u32, token(*t))));
                }
            }
            let per_row = 1 + if reference.is_some() { TOP } else { 0 };
            let step = Rows {
                slot: 0,
                position: at as u32,
                tokens: &ids[at..at + n],
                direct: true,
                wanted: Wanted::All,
            };
            let scored = session
                .step_scored(&[step], Scoring { top: TOP as u8, scores: &scores })
                .expect("a step");
            for i in 0..n {
                let own = &scored.scores[i * per_row..(i + 1) * per_row];
                let has_target = at + i + 1 < ids.len();
                let target = ids.get(at + i + 1).copied().unwrap_or(0);
                rows.push(row_of(scored.picks[i], &scored.logprobs[i], own, has_target, target));
                logits.push(own[1..].to_vec());
            }
            at += n;
        }
        let time = begun.elapsed().as_secs_f64();
        write_rows(&out.join(format!("{name}.rows")), &rows);
        let nll: Vec<f64> =
            rows.iter().filter(|r| r.nll.is_finite()).map(|r| f64::from(r.nll)).collect();
        let mean = nll.iter().sum::<f64>() / nll.len().max(1) as f64;
        println!(
            "RES text {name}: {} tokens in steps of {chunk} rows, {time:.1} s; NLL {mean:.5}, ppl {:.4}",
            ids.len(),
            mean.exp()
        );
        if let Some(reference) = &reference {
            let mut text = Against::default();
            let mut last = Against::default();
            let mut turns = Against::default();
            let quarter = rows.len() * 3 / 4;
            let assistant = assistant_rows(&ids, &encode_special);
            let mut kept = Vec::with_capacity(rows.len() * 8);
            for (i, (ours, theirs)) in rows.iter().zip(reference).enumerate() {
                for value in text.add(ours, &logits[i], theirs) {
                    kept.extend_from_slice(&value.to_le_bytes());
                }
                all.add(ours, &logits[i], theirs);
                if i >= quarter {
                    last.add(ours, &logits[i], theirs);
                }
                if assistant[i] {
                    turns.add(ours, &logits[i], theirs);
                }
            }
            let path = out.join(format!("{name}.against"));
            std::fs::write(&path, kept).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            text.report(&name);
            last.report(&format!("{name}, last quarter"));
            turns.report(&format!("{name}, the assistant's turns"));
        }
    }
    if against.is_some() {
        all.report("all texts");
    }

    for path in files(dir, "prompt") {
        let name = path.file_stem().expect("a name").to_string_lossy().into_owned();
        let ids = encode(&path);
        let (head, last) = ids.split_at(ids.len() - 1);
        super::feed(session, head, 0, chunk, Wanted::None);
        let mut rows: Vec<Row> = Vec::new();
        let mut token = last[0];
        while rows.len() < args.generate {
            let step = Rows {
                slot: 0,
                position: (head.len() + rows.len()) as u32,
                tokens: &[token],
                direct: true,
                wanted: Wanted::Last,
            };
            let scored = session
                .step_scored(&[step], Scoring { top: TOP as u8, scores: &[] })
                .expect("a step");
            let row =
                row_of(scored.picks[0], &scored.logprobs[0], &[], false, scored.picks[0].token);
            token = row.pick;
            rows.push(row);
            if tokenizer.is_end_of_generation(token) {
                break;
            }
        }
        write_rows(&out.join(format!("{name}.gen")), &rows);
        let tokens: Vec<u32> = rows.iter().map(|r| r.pick).collect();
        let text = |t: &[u32]| {
            String::from_utf8_lossy(&tokenizer.decode(t, false).expect("decodable tokens"))
                .into_owned()
        };
        let Some(dir) = against else {
            println!("RES greedy {name}: {} tokens: {:?}", tokens.len(), text(&tokens));
            continue;
        };
        let reference = read_rows(&dir.join(format!("{name}.gen")));
        let theirs: Vec<u32> = reference.iter().map(|r| r.pick).collect();
        let same = tokens.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
        if same == tokens.len() && same == theirs.len() {
            println!("RES greedy {name}: the same {same} tokens");
            continue;
        }
        let margin = reference.get(same).map(|r| {
            let ours = tokens.get(same).copied().unwrap_or(u32::MAX);
            r.top.iter().find(|(t, _)| *t == ours).map(|(_, lp)| r.top[0].1 - lp)
        });
        let judged = match margin {
            Some(Some(m)) if m < NEAR_TIE => format!("a near tie, the reference's margin {m:.3}"),
            Some(Some(m)) => format!("NOT a near tie: the reference's margin {m:.3}"),
            Some(None) => "NOT a near tie: our token is not among the reference's 20".into(),
            None => "after the reference's end".into(),
        };
        println!(
            "RES greedy {name}: the texts part after {same} of {} tokens, {judged}\n--- ours ---\n{}\n--- reference ---\n{}\n-------------",
            theirs.len(),
            text(&tokens),
            text(&theirs),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The log of the softmax's denominator of `logits`.
    fn log_sum_exp(logits: &[f32]) -> f64 {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + logits.iter().map(|l| (f64::from(*l) - max).exp()).sum::<f64>().ln()
    }

    /// A row over a whole vocabulary of `logits`, as a run reports it: the
    /// most probable tokens (up to 20; the rest `(u32::MAX, -inf)`, as a short
    /// record leaves them), the pick and the log of the denominator.
    fn row(logits: &[f32], target: u32) -> Row {
        let logz = log_sum_exp(logits) as f32;
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b)));
        let mut top = [(u32::MAX, f32::NEG_INFINITY); TOP];
        for (entry, token) in top.iter_mut().zip(&order) {
            *entry = (*token, logits[*token as usize] - logz);
        }
        Row { target, pick: order[0], logz, nll: logz - logits[target as usize], top }
    }

    /// Our logits of the reference's tokens, as a run `--against` names them.
    fn named(ours: &[f32], reference: &Row) -> Vec<f32> {
        let token = |t: u32| if t == u32::MAX { 0 } else { t };
        reference.top.iter().map(|(t, _)| ours[token(*t) as usize]).collect()
    }

    /// KL(p || q) over the whole vocabulary.
    fn kl(p: &[f32], q: &[f32]) -> f64 {
        let (zp, zq) = (log_sum_exp(p), log_sum_exp(q));
        p.iter()
            .zip(q)
            .map(|(a, b)| {
                let (lp, lq) = (f64::from(*a) - zp, f64::from(*b) - zq);
                lp.exp() * (lp - lq)
            })
            .sum()
    }

    /// With a vocabulary smaller than the 20 tokens a row reports, the
    /// partition is the vocabulary, so the KL is the whole KL; the unused
    /// entries (log-probability -inf) are left out.
    #[test]
    fn a_small_vocabulary_gives_the_whole_divergence() {
        let p = [2.0, 1.5, 0.3, -1.0, -4.0, 0.9];
        let q = [1.8, 1.7, 0.1, -0.5, -3.0, 1.0];
        let (reference, ours) = (row(&p, 1), row(&q, 1));
        let mut against = Against::default();
        let [row_kl, margin] = against.add(&ours, &named(&q, &reference), &reference);
        let want = kl(&p, &q);
        assert!((f64::from(row_kl) - want).abs() < 1e-6, "{row_kl} against {want}");
        assert!((against.kl[0] - want).abs() < 1e-6);
        // Both pick token 0.
        assert!(margin.is_nan());
        assert_eq!((against.agree, against.flips.len()), (1, 0));
        // The NLL of the target, ours and the reference's.
        assert_eq!(against.nll.2, 1);
        assert!((against.nll.0 - (log_sum_exp(&q) - 1.7)).abs() < 1e-5);
        assert!((against.nll.1 - (log_sum_exp(&p) - 1.5)).abs() < 1e-5);
    }

    /// Over a vocabulary larger than 20 tokens, the KL of the partition {the
    /// reference's 20, the rest} is what the formula gives, a lower bound of
    /// the whole KL, and zero for the same distribution.
    #[test]
    fn a_large_vocabulary_gives_the_divergence_of_the_partition() {
        let p: Vec<f32> =
            (0..64).map(|i| ((i * 37) % 17) as f32 * 0.3 - (i as f32) * 0.05).collect();
        let q: Vec<f32> =
            p.iter().enumerate().map(|(i, l)| l + ((i * 13) % 7) as f32 * 0.1).collect();
        let (reference, ours) = (row(&p, 3), row(&q, 3));
        let mut against = Against::default();
        let [row_kl, _] = against.add(&ours, &named(&q, &reference), &reference);

        let (zp, zq) = (log_sum_exp(&p), log_sum_exp(&q));
        let named_tokens: Vec<usize> = reference.top.iter().map(|(t, _)| *t as usize).collect();
        let (mut want, mut p_in, mut q_in) = (0.0, 0.0, 0.0);
        for &t in &named_tokens {
            let (lp, lq) = (f64::from(p[t]) - zp, f64::from(q[t]) - zq);
            want += lp.exp() * (lp - lq);
            p_in += lp.exp();
            q_in += lq.exp();
        }
        want += (1.0 - p_in) * ((1.0 - p_in) / (1.0 - q_in)).ln();
        assert!((f64::from(row_kl) - want).abs() < 1e-5, "{row_kl} against {want}");
        assert!(f64::from(row_kl) <= kl(&p, &q) + 1e-6);
        assert!(f64::from(row_kl) > 0.0);

        let [same, _] = against.add(&reference, &named(&p, &reference), &reference);
        assert!(same.abs() < 1e-6, "{same}");
    }

    /// Where the picks differ, the margin is the reference's logit of its pick
    /// less its logit of ours (positive); a pick the reference did not report
    /// has no margin and counts as no near tie.
    #[test]
    fn a_flip_has_the_references_margin() {
        let p = [1.0, 0.9, 0.2, -2.0];
        let reference = row(&p, 0);

        let q = [0.8, 1.0, 0.2, -2.0];
        let ours = row(&q, 0);
        let mut against = Against::default();
        let [_, margin] = against.add(&ours, &named(&q, &reference), &reference);
        assert_eq!(ours.pick, 1);
        assert!((margin - 0.1).abs() < 1e-5, "{margin}");
        assert_eq!(against.flips.len(), 1);
        assert!((against.flips[0].unwrap() - 0.1).abs() < 1e-5);

        // A reference that reports only two tokens, and our pick is a third.
        let mut short = reference.clone();
        for entry in &mut short.top[2..] {
            *entry = (u32::MAX, f32::NEG_INFINITY);
        }
        let r = [1.0, 0.9, 3.0, -2.0];
        let ours = row(&r, 0);
        let [_, margin] = against.add(&ours, &named(&r, &short), &short);
        assert_eq!(ours.pick, 2);
        assert_eq!(margin, f32::INFINITY);
        assert_eq!(against.flips[1], None);
        assert_eq!(against.agree, 0);
    }

    /// A row as a step brings it back: the denominator from the pick's logit
    /// and log-probability, the NLL from the named logit of the target.
    #[test]
    fn a_step_row_has_its_denominator_and_likelihood() {
        let mut logprobs = ares_sampler::LogprobOut::NONE;
        logprobs.n = 2;
        logprobs.chosen = -0.25;
        logprobs.token[..2].copy_from_slice(&[7, 3]);
        logprobs.logprob[..2].copy_from_slice(&[-0.25, -1.5]);
        let pick = ares_runtime::Pick { token: 7, logit: 4.0, aux: 0.0 };
        let row = row_of(pick, &logprobs, &[2.0], true, 3);
        assert_eq!((row.pick, row.target), (7, 3));
        assert_eq!(row.logz, 4.25);
        assert_eq!(row.nll, 2.25);
        assert_eq!(&row.top[..3], &[(7, -0.25), (3, -1.5), (u32::MAX, f32::NEG_INFINITY)]);
        assert!(row_of(pick, &logprobs, &[], false, 7).nll.is_nan());
    }

    /// The rows of a chat that predict a token of an assistant's turn, its end
    /// included, and none of the user's.
    #[test]
    fn the_assistants_turns_are_the_rows_after_its_start() {
        let encode = |text: &str| match text {
            "<|im_start|>assistant" => vec![1, 2],
            "<|im_end|>" => vec![3],
            other => panic!("{other}"),
        };
        //          0  1  2  3  4  5  6  7  8  9  10 11
        let ids = [9, 1, 2, 5, 6, 3, 9, 1, 2, 7, 3, 8];
        let rows = assistant_rows(&ids, &encode);
        let marked: Vec<usize> = (0..ids.len()).filter(|i| rows[*i]).collect();
        assert_eq!(marked, [2, 3, 4, 8, 9]);
    }

    /// The rows survive the file.
    #[test]
    fn rows_are_read_as_written() {
        let rows = [row(&[0.5, 1.0, -1.0], 2), row(&[3.0, 1.0], 1)];
        let dir = std::env::temp_dir().join(format!("ares-quality-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.rows");
        write_rows(&path, &rows);
        let back = read_rows(&path);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(back.len(), 2);
        for (a, b) in rows.iter().zip(&back) {
            assert_eq!(
                (a.target, a.pick, a.logz.to_bits(), a.nll.to_bits()),
                (b.target, b.pick, b.logz.to_bits(), b.nll.to_bits())
            );
            assert_eq!(a.top.map(|(t, l)| (t, l.to_bits())), b.top.map(|(t, l)| (t, l.to_bits())));
        }
    }
}
