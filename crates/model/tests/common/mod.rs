//! A small `qwen35` model with made-up weights, written with `GgufBuilder`, and
//! an independent implementation of its forward pass.
//!
//! The independent implementation shares nothing with the crate under test
//! except the dequantizer: it takes the weights as the plain arrays they were
//! generated as, recomputes whole sequences in `f64` with the formulas of the
//! architecture document written out literally (dense matrices, a zero-padded
//! convolution, a recurrence from the empty state), and keeps no state.
//!
//! Beside it: a small DFlash drafter (`dflash`), what the tests that open GPUs
//! share (`gpu`), the small helpers of all tests (`helpers`), and a model in
//! front of the engine that forwards everything a test does not change
//! (`model`).

#![allow(dead_code)]

pub mod dflash;
pub mod gpu;
pub mod helpers;
pub mod model;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ares_gguf::Gguf;
use ares_model::qwen35::synthetic::{Shape as SyntheticShape, Synthetic};
use ares_tokenizer::Tokenizer;

#[allow(unused_imports)]
pub use ares_model::qwen35::synthetic::{Shape as Spec, Synthetic as Synth, Tensor};

/// The model file at `path` and its tokenizer, which a model is opened with.
pub fn opened(path: impl AsRef<Path>) -> (Gguf, Tokenizer) {
    let gguf = Gguf::open(path).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    (gguf, tokenizer)
}

/// The path to the served synthetic `qwen35` file of this test binary,
/// written once, with `q4_K` matrices, the byte-level vocabulary and the
/// printable output head (`Shape::served`).
pub fn synthetic_qwen35_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("ares-model-qwen35-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("served.gguf");
        Synthetic::new(SyntheticShape::served()).write(&path).unwrap();
        path
    })
    .clone()
}

/// The path to the served synthetic `qwen35` file with its next-token block
/// in the file (`Shape::nextn = true`).
pub fn synthetic_qwen35_nextn_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("ares-model-qwen35-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("served-nextn.gguf");
        let shape = SyntheticShape { nextn: true, ..SyntheticShape::served() };
        Synthetic::new(shape).write(&path).unwrap();
        path
    })
    .clone()
}

/// A deterministic prompt of `n` token ids for a synthetic `qwen35` model of
/// `n_vocab` tokens.
pub fn synthetic_prompt(n: usize, n_vocab: usize, seed: u64) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + seed as usize * 11 + 5) % n_vocab) as u32).collect()
}

/// A fresh directory under the system temp dir, removed when dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("ares-model-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self) -> &std::path::Path {
        &self.0
    }

    pub fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The independent implementation.
// ---------------------------------------------------------------------------

/// What the independent implementation computes for a whole sequence.
pub struct Naive {
    /// `hidden[block][row]`.
    pub hidden: Vec<Vec<Vec<f64>>>,
    /// The logits of every row.
    pub logits: Vec<Vec<f64>>,
}

fn mat(m: &Synth, name: &str) -> (usize, usize, Vec<f64>) {
    let t = m.tensor(name);
    (t.dims[0] as usize, t.dims[1] as usize, t.values.iter().map(|&v| f64::from(v)).collect())
}

fn vecs(m: &Synth, name: &str) -> Vec<f64> {
    m.tensor(name).values.iter().map(|&v| f64::from(v)).collect()
}

/// `W x` with `W` stored `[rows][cols]`.
fn mv(w: &(usize, usize, Vec<f64>), x: &[f64]) -> Vec<f64> {
    let (cols, rows, data) = w;
    assert_eq!(x.len(), *cols);
    (0..*rows).map(|r| (0..*cols).map(|c| data[r * cols + c] * x[c]).sum()).collect()
}

fn rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(v, w)| v / (mean + eps).sqrt() * w).collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

pub fn naive(m: &Synth, tokens: &[u32]) -> Naive {
    let s = &m.shape;
    let eps = f64::from(s.eps);
    let n = tokens.len();
    let embd = mat(m, "token_embd.weight");
    let mut x: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| embd.2[t as usize * s.n_embd..(t as usize + 1) * s.n_embd].to_vec())
        .collect();
    let mut hidden = Vec::new();

    for l in 0..s.n_layer {
        let p = |what: &str| format!("blk.{l}.{what}");
        let h: Vec<Vec<f64>> =
            x.iter().map(|r| rms(r, &vecs(m, &p("attn_norm.weight")), eps)).collect();
        let mixed =
            if s.is_attention(l) { naive_attention(m, l, &h) } else { naive_recurrent(m, l, &h) };
        for (xr, mr) in x.iter_mut().zip(&mixed) {
            for (a, b) in xr.iter_mut().zip(mr) {
                *a += b;
            }
        }
        let (gate, up, down) = (
            mat(m, &p("ffn_gate.weight")),
            mat(m, &p("ffn_up.weight")),
            mat(m, &p("ffn_down.weight")),
        );
        let post = vecs(m, &p("post_attention_norm.weight"));
        for xr in x.iter_mut() {
            let h = rms(xr, &post, eps);
            let (g, u) = (mv(&gate, &h), mv(&up, &h));
            let act: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            for (a, b) in xr.iter_mut().zip(mv(&down, &act)) {
                *a += b;
            }
        }
        hidden.push(x.clone());
        assert_eq!(x.len(), n);
    }

    let out_norm = vecs(m, "output_norm.weight");
    let head = if s.tied { mat(m, "token_embd.weight") } else { mat(m, "output.weight") };
    let logits = x.iter().map(|r| mv(&head, &rms(r, &out_norm, eps))).collect();
    Naive { hidden, logits }
}

fn naive_recurrent(m: &Synth, l: usize, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let s = &m.shape;
    let p = |what: &str| format!("blk.{l}.{what}");
    let eps = f64::from(s.eps);
    let (qkv_w, z_w) = (mat(m, &p("attn_qkv.weight")), mat(m, &p("attn_gate.weight")));
    let (beta_w, alpha_w) = (mat(m, &p("ssm_beta.weight")), mat(m, &p("ssm_alpha.weight")));
    let conv_w = vecs(m, &p("ssm_conv1d.weight"));
    let (dt_bias, a) = (vecs(m, &p("ssm_dt.bias")), vecs(m, &p("ssm_a")));
    let (norm_w, out_w) = (vecs(m, &p("ssm_norm.weight")), mat(m, &p("ssm_out.weight")));
    let (kd, vd, cd, d) = (s.key_dim(), s.value_dim(), s.conv_dim(), s.state);
    let n = h.len();

    let qkv: Vec<Vec<f64>> = h.iter().map(|r| mv(&qkv_w, r)).collect();
    // Causal convolution with zeros before the first token, then silu.
    let conv: Vec<Vec<f64>> = (0..n)
        .map(|t| {
            (0..cd)
                .map(|c| {
                    let sum: f64 = (0..s.conv_kernel)
                        .map(|i| {
                            // tap i multiplies the input i - (kernel - 1) steps ago.
                            let back = s.conv_kernel - 1 - i;
                            if t >= back {
                                conv_w[c * s.conv_kernel + i] * qkv[t - back][c]
                            } else {
                                0.0
                            }
                        })
                        .sum();
                    silu(sum)
                })
                .collect()
        })
        .collect();

    let unit = |v: &[f64]| -> Vec<f64> {
        let norm = (v.iter().map(|x| x * x).sum::<f64>() + eps).sqrt();
        v.iter().map(|x| x / norm).collect()
    };
    // One state per value head: S[k index][v index].
    let mut state = vec![vec![vec![0.0f64; d]; d]; s.v_heads];
    let mut out = Vec::new();
    for t in 0..n {
        let z = mv(&z_w, &h[t]);
        let beta_in = mv(&beta_w, &h[t]);
        let alpha = mv(&alpha_w, &h[t]);
        let mut gated = vec![0.0f64; vd];
        for head in 0..s.v_heads {
            let kh = head % s.k_heads;
            let q = unit(&conv[t][kh * d..(kh + 1) * d]);
            let k = unit(&conv[t][kd + kh * d..kd + (kh + 1) * d]);
            let v = &conv[t][2 * kd + head * d..2 * kd + (head + 1) * d];
            let beta = sigmoid(beta_in[head]);
            let g = (alpha[head] + dt_bias[head]).exp().ln_1p() * a[head];
            let st = &mut state[head];
            for row in st.iter_mut() {
                for e in row.iter_mut() {
                    *e *= g.exp();
                }
            }
            // kv_mem[j] = sum_i S[i][j] k[i]
            let kv_mem: Vec<f64> = (0..d).map(|j| (0..d).map(|i| st[i][j] * k[i]).sum()).collect();
            let delta: Vec<f64> = (0..d).map(|j| (v[j] - kv_mem[j]) * beta).collect();
            for i in 0..d {
                for j in 0..d {
                    st[i][j] += k[i] * delta[j];
                }
            }
            let o: Vec<f64> = (0..d)
                .map(|j| (0..d).map(|i| st[i][j] * q[i]).sum::<f64>() / (d as f64).sqrt())
                .collect();
            let normed = rms(&o, &norm_w, eps);
            for j in 0..d {
                gated[head * d + j] = normed[j] * silu(z[head * d + j]);
            }
        }
        out.push(mv(&out_w, &gated));
    }
    out
}

fn naive_attention(m: &Synth, l: usize, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let s = &m.shape;
    let p = |what: &str| format!("blk.{l}.{what}");
    let eps = f64::from(s.eps);
    let (qw, kw, vw, ow) = (
        mat(m, &p("attn_q.weight")),
        mat(m, &p("attn_k.weight")),
        mat(m, &p("attn_v.weight")),
        mat(m, &p("attn_output.weight")),
    );
    let (qn, kn) = (vecs(m, &p("attn_q_norm.weight")), vecs(m, &p("attn_k_norm.weight")));
    let (hd, n) = (s.head_dim, h.len());
    let half = s.rope_dim / 2;
    let rope = |v: &mut Vec<f64>, pos: usize| {
        for i in 0..half {
            let angle =
                pos as f64 * f64::from(s.rope_base).powf(-2.0 * i as f64 / s.rope_dim as f64);
            let (c, sn) = (angle.cos(), angle.sin());
            let (x0, x1) = (v[i], v[i + half]);
            v[i] = x0 * c - x1 * sn;
            v[i + half] = x0 * sn + x1 * c;
        }
    };
    let mut qs = Vec::new();
    let mut gates = Vec::new();
    let mut ks = Vec::new();
    let mut vs = Vec::new();
    for (t, row) in h.iter().enumerate() {
        let qg = mv(&qw, row);
        let mut q = Vec::new();
        let mut gate = Vec::new();
        for head in 0..s.n_head {
            let chunk = &qg[head * 2 * hd..(head + 1) * 2 * hd];
            let mut qh = rms(&chunk[..hd], &qn, eps);
            rope(&mut qh, t);
            q.push(qh);
            gate.extend_from_slice(&chunk[hd..]);
        }
        let kv = mv(&kw, row);
        let k: Vec<Vec<f64>> = (0..s.n_head_kv)
            .map(|head| {
                let mut kh = rms(&kv[head * hd..(head + 1) * hd], &kn, eps);
                rope(&mut kh, t);
                kh
            })
            .collect();
        qs.push(q);
        gates.push(gate);
        ks.push(k);
        vs.push(mv(&vw, row));
    }
    let group = s.n_head / s.n_head_kv;
    (0..n)
        .map(|t| {
            let mut cat = Vec::new();
            for head in 0..s.n_head {
                let kvh = head / group;
                let scores: Vec<f64> = (0..=t)
                    .map(|j| {
                        qs[t][head].iter().zip(&ks[j][kvh]).map(|(a, b)| a * b).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let total: f64 = e.iter().sum();
                for d in 0..hd {
                    let o: f64 = (0..=t).map(|j| e[j] / total * vs[j][kvh * hd + d]).sum();
                    cat.push(o * sigmoid(gates[t][head * hd + d]));
                }
            }
            mv(&ow, &cat)
        })
        .collect()
}
