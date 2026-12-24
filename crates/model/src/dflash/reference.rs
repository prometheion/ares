//! The DFlash drafter on the CPU, in f32: what the device part is held to.
//!
//! Two operations, as the model's steps use them:
//!
//! - **inject**: for each computed row of the model, its taps (the residual
//!   stream before the target layers, concatenated) are fused,
//!   `g = norm(fc . taps)`, and every layer's key and value of `g` (keys with
//!   the per-head norm and the rotary turn of the row's position) are stored
//!   at that position;
//! - **pass**: the block `[newest token, mask x (block - 1)]` at the next
//!   positions runs through the layers, each row attending to the stored
//!   cells of the last `window` positions before it and to the rows of the
//!   block (every row, or with a causal drafter the rows up to its own); the
//!   final norm, the model's head, the best `top_k`
//!   tokens of rows 1 to `block - 1` and the selector's scores between the
//!   candidates of neighbouring rows make the *lattice*, and the greedy walk
//!   through it is the chain of drafts.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use ares_gpu::WeightLayout;

use super::config::{Config, LayerWeights, Matrix, Weights};

/// `x` (rows of `m.cols()` values) times the matrix: rows of `m.rows()`
/// values. The weights are decoded a row at a time, on all cores.
pub fn product(m: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    let (n_in, n_out) = (m.cols(), m.rows());
    let rows = x.len() / n_in;
    assert_eq!(rows * n_in, x.len(), "the input is not rows of {n_in} values");
    let mut y = vec![0f32; rows * n_out];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = n_out.div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let range = (t * per).min(n_out)..((t + 1) * per).min(n_out);
                scope.spawn(move || {
                    let mut w = vec![0f32; n_in];
                    let mut out = vec![0f32; rows * range.len()];
                    for (k, o) in range.clone().enumerate() {
                        m.decode_row(o, &mut w);
                        for r in 0..rows {
                            let xr = &x[r * n_in..(r + 1) * n_in];
                            out[r * range.len() + k] = dot(&w, xr);
                        }
                    }
                    (range, out)
                })
            })
            .collect();
        for handle in handles {
            let (range, out) = handle.join().expect("a product thread");
            for r in 0..rows {
                y[r * n_out + range.start..r * n_out + range.end]
                    .copy_from_slice(&out[r * range.len()..(r + 1) * range.len()]);
            }
        }
    });
    y
}

/// `x` as the device's weight kernels read it: each 32 values as integers of
/// at most 127 times the largest magnitude among them over 127
/// ([`ares_quant::act`]).
pub fn round_activations(x: &[f32]) -> Vec<f32> {
    ares_quant::act::dequantized(x)
}

/// `x` times the matrix `m` as the products of a device read their activations that lays its
/// matrices out in `layout` (`ares_gpu::Kernels::layout_for`): in f16 for the matrices in the
/// device layout (the types `ares_quant::layout` lays out) and the float matrices (BF16), in 8
/// bits ([`round_activations`]) for the other quantized ones, which are all of them on a device
/// that keeps the file's layout. The device layout's weights are f16 too (a value is
/// `S * code + C` with S and C rounded to f16 first): its product is 1e-3 from this one, not
/// exactly it.
pub fn product_like_device(m: &Matrix<'_>, layout: WeightLayout, x: &[f32]) -> Vec<f32> {
    let laid = layout == WeightLayout::Device && ares_quant::layout::has_layout(m.ty(), m.cols());
    if m.ty().is_quantized() && !laid {
        return product(m, &round_activations(x));
    }
    let f16: Vec<f32> =
        x.iter().map(|v| ares_quant::f16_to_f32(ares_quant::f32_to_f16(*v))).collect();
    product(m, &f16)
}

/// Row `token` of a table of rows (the selector's), decoded.
pub fn table_row(m: &Matrix<'_>, token: u32) -> Vec<f32> {
    let mut out = vec![0f32; m.cols()];
    m.decode_row(token as usize, &mut out);
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// RMS norm of each row of `x` (rows of `w.len()` values), times `w`.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let mean = row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v *= scale * w;
        }
    }
}

/// Turns each head of `x` (heads of `dim` values) by `position`, in the pairs
/// `(i, i + dim / 2)`.
pub fn rope(x: &mut [f32], dim: usize, position: u32, base: f32) {
    let half = dim / 2;
    for head in x.chunks_exact_mut(dim) {
        for i in 0..half {
            let theta = position as f32 * base.powf(-2.0 * i as f32 / dim as f32);
            let (sin, cos) = theta.sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

/// The dynamic convolution over the rows of one block: row `t`, channel `c`
/// is `sum over taps j of (dynamic[t][g(c), j, side] + base[c, j, side]) *
/// x[t - j][c]`, where a row before the block is zero and `g(c)` is the
/// channel's group.
pub fn conv(c: &Config, x: &[f32], dynamic: &[f32], base: &[f32], side: usize) -> Vec<f32> {
    let (d, k, groups) = (c.n_embd, c.conv_kernel, c.conv_groups());
    let rows = x.len() / d;
    let mut y = vec![0f32; x.len()];
    for t in 0..rows {
        for ch in 0..d {
            let g = ch / c.conv_group;
            let mut sum = 0f32;
            for j in 0..k.min(rows) {
                if t < j {
                    continue;
                }
                let at = j + k * side;
                let w = dynamic[t * c.conv_values() + g + groups * at] + base[ch + d * at];
                sum += w * x[(t - j) * d + ch];
            }
            y[t * d + ch] = sum;
        }
    }
    y
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The key and the value of one cell, each `n_head_kv * head_dim` values.
pub type Cell = (Vec<f32>, Vec<f32>);

/// The keys and values the drafter stored for a sequence, per layer and
/// position.
#[derive(Clone, Debug, Default)]
pub struct Cells {
    /// `[layer][position] -> (k, v)`.
    pub layers: Vec<HashMap<u32, Cell>>,
}

/// One pass's candidates and scores: for each draft position `j` (rows 1 to
/// `block - 1` of the block), the `top_k` best tokens of the head (by their
/// logits, the best first) and their logits, and the scores of each
/// candidate after each candidate of the position before (`scores[j][p][c]`;
/// position 1 follows the newest token, so its rows are all one row).
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    pub tokens: Vec<Vec<u32>>,
    pub unary: Vec<Vec<f32>>,
    pub scores: Vec<Vec<Vec<f32>>>,
    /// The final hidden state of every row of the block, after the norm.
    pub hidden: Vec<f32>,
}

/// A candidate of an MTP link: the block's best tokens, their logits, and the
/// pick its greedy chain takes.
#[derive(Clone, Copy, Debug)]
pub struct MtpLink<'a> {
    pub tokens: &'a [u32],
    pub logits: &'a [f32],
    pub pick: u32,
}

/// One node of a [`DraftTree`]: a draft token at a depth, the node before it
/// in the tree, and the chance that its whole path is accepted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeNode {
    /// The node before it, or `None` for a token after the newest token.
    pub parent: Option<usize>,
    /// How many draft tokens from the newest token it is (1 for a root child).
    pub depth: u32,
    pub token: u32,
    /// The chance that the token and every draft on its path are accepted
    /// (`log_chance.exp()`).
    pub chance: f64,
    /// The natural logarithm of `chance`.
    pub log_chance: f64,
}

/// A tree of drafts in best-first order: every parent comes before its
/// children and the nodes are in non-increasing order of path chance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftTree {
    pub nodes: Vec<TreeNode>,
}

impl DraftTree {
    /// The parent of every node as an offer parent index, `-1` for a root
    /// child.
    pub fn parents(&self) -> Vec<i32> {
        self.nodes.iter().map(|n| n.parent.map_or(-1, |p| p as i32)).collect()
    }

    /// The path chance of every node, in offer order.
    pub fn chances(&self) -> Vec<f64> {
        self.nodes.iter().map(|n| n.chance).collect()
    }

    /// The longest prefix of `truth` (the tokens after the newest token) that
    /// follows the tree from one of its roots, as node indices. The tree is
    /// accepted along the text, exactly as a chain is.
    pub fn accepted_path(&self, truth: &[u32]) -> Vec<usize> {
        let mut path = Vec::new();
        let mut at: Option<usize> = None;
        for &token in truth {
            let next = self.nodes.iter().position(|node| node.parent == at && node.token == token);
            match next {
                Some(index) => {
                    path.push(index);
                    at = Some(index);
                }
                None => break,
            }
        }
        path
    }

    /// How many tokens of `truth` the tree accepts.
    pub fn accepted(&self, truth: &[u32]) -> usize {
        self.accepted_path(truth).len()
    }
}

/// The shape of a tree grown from a DFlash lattice and MTP links.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreePolicy {
    /// The most nodes the tree has.
    pub nodes: usize,
    /// How much of the selector's edge is added to the head's logit (`w_e`).
    pub weight: f32,
    /// The temperature the selector's logits are divided by (`scale`).
    pub scale: f32,
    /// The most children one node has.
    pub branch: usize,
    /// The share of the MTP candidates on the spine (`alpha`).
    pub alpha: f64,
    /// How many links of the MTP chain add their candidates to the spine.
    pub spine_links: usize,
}

impl TreePolicy {
    /// The TensorFold weights of the study: score `(unary + 0.6 * (selector -
    /// unary)) / 1.5`, at most four children a node.
    pub fn dflash(nodes: usize) -> Self {
        Self { nodes, weight: 0.6, scale: 1.5, branch: 4, alpha: 0.5, spine_links: 0 }
    }

    /// The selector's own scores: weight 1, scale 1, up to sixteen children.
    pub fn dflash_raw(nodes: usize) -> Self {
        Self { nodes, weight: 1.0, scale: 1.0, branch: 16, alpha: 0.5, spine_links: 0 }
    }

    /// The MTP block's chain and its other candidates as children: eight
    /// children a node, the chain's own pick on the spine.
    pub fn mtp(nodes: usize) -> Self {
        Self { nodes, weight: 0.6, scale: 1.5, branch: 8, alpha: 1.0, spine_links: usize::MAX }
    }

    /// The DFlash tree with the first `spine_links` links of the MTP chain mixed
    /// into its spine, half and half.
    pub fn mixed(nodes: usize, spine_links: usize) -> Self {
        Self { spine_links, ..Self::dflash(nodes) }
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapItem {
    log_chance: f64,
    sequence: usize,
    parent: Option<usize>,
    depth: u32,
    token: u32,
    pred: Option<usize>,
    spine: bool,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    /// A max-heap by path chance, ties by insertion order (lower first).
    fn cmp(&self, other: &Self) -> Ordering {
        self.log_chance
            .total_cmp(&other.log_chance)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

/// The probabilities of a row of logits after a softmax. A value that is
/// not finite makes the row no probabilities at all, as the device kernel
/// returns no children for it.
fn softmax(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let values: Vec<f64> = values.collect();
    if values.iter().any(|v| !v.is_finite()) {
        return vec![0.0; values.len()];
    }
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = values.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(f64::MIN_POSITIVE);
    exps.into_iter().map(|e| e / sum).collect()
}

/// The children of a node at DFlash position `depth` after candidate `pred`
/// (`None`: a token that is not one of the previous position's candidates,
/// the head's logits alone). Returns the candidate index and its probability.
fn dflash_children(
    lattice: &Lattice,
    depth: usize,
    pred: Option<usize>,
    policy: TreePolicy,
) -> Vec<(usize, f64)> {
    let unary = &lattice.unary[depth];
    let logits = |i: usize| -> f64 {
        let u = f64::from(unary[i]);
        let score = match pred {
            Some(p) => u + f64::from(policy.weight) * (f64::from(lattice.scores[depth][p][i]) - u),
            None => u,
        };
        score / f64::from(policy.scale)
    };
    softmax((0..unary.len()).map(logits)).into_iter().enumerate().collect()
}

impl Lattice {
    /// The greedy walk: at each position the candidate with the highest score
    /// after the pick before, and how sure the scores are of it (its share of
    /// their softmax).
    pub fn chain(&self) -> Vec<(u32, f32)> {
        let mut out = Vec::with_capacity(self.tokens.len());
        let mut before = 0usize;
        for (j, scores) in self.scores.iter().enumerate() {
            let row = &scores[before];
            let best = argmax(row);
            let sum: f32 = row.iter().map(|s| (s - row[best]).exp()).sum();
            out.push((self.tokens[j][best], 1.0 / sum));
            before = best;
        }
        out
    }

    /// The best-first tree of at most `nodes` nodes from this lattice, with
    /// the TensorFold weights ([`TreePolicy::dflash`]).
    pub fn tree(&self, nodes: usize) -> DraftTree {
        grow_tree(Some(self), None, TreePolicy::dflash(nodes))
    }

    /// [`Lattice::tree`] with the selector's own scores and up to sixteen
    /// children a node ([`TreePolicy::dflash_raw`]).
    pub fn raw_tree(&self, nodes: usize) -> DraftTree {
        grow_tree(Some(self), None, TreePolicy::dflash_raw(nodes))
    }

    /// The DFlash tree with the first `spine_links` links of the MTP chain
    /// mixed into its spine (`mixed-m` of the study).
    pub fn mixed_tree(&self, links: &[MtpLink<'_>], nodes: usize, spine_links: usize) -> DraftTree {
        grow_tree(Some(self), Some(links), TreePolicy::mixed(nodes, spine_links))
    }
}

/// The MTP block's chain and its other candidates as a tree
/// ([`TreePolicy::mtp`]).
pub fn mtp_tree(links: &[MtpLink<'_>], nodes: usize) -> DraftTree {
    grow_tree(None, Some(links), TreePolicy::mtp(nodes))
}

/// Grows a best-first tree of at most `policy.nodes` nodes from a DFlash
/// lattice, MTP links, or both: at each node its children are the
/// candidates of the next depth, ranked by their probability; the spine holds
/// the MTP chain's picks, and its first `policy.spine_links` links mix the
/// MTP candidates into the DFlash children with weight `policy.alpha`.
pub fn grow_tree(
    lattice: Option<&Lattice>,
    links: Option<&[MtpLink<'_>]>,
    policy: TreePolicy,
) -> DraftTree {
    let depth_max = match (lattice, links) {
        (Some(lattice), _) => lattice.scores.len(),
        (None, Some(links)) => links.len(),
        (None, None) => 0,
    };
    let mut nodes = Vec::with_capacity(policy.nodes);
    let mut heap = BinaryHeap::new();
    let mut sequence = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn children(
        heap: &mut BinaryHeap<HeapItem>,
        sequence: &mut usize,
        lattice: Option<&Lattice>,
        links: Option<&[MtpLink<'_>]>,
        policy: TreePolicy,
        depth_max: usize,
        parent: Option<usize>,
        depth: usize,
        pred: Option<usize>,
        log_chance: f64,
        spine: bool,
    ) {
        if depth >= depth_max {
            return;
        }
        let mut mixed: Vec<(u32, f64, Option<usize>)> = Vec::new();
        if let Some(lattice) = lattice.filter(|l| depth < l.tokens.len()) {
            for (candidate, probability) in dflash_children(lattice, depth, pred, policy) {
                let token = lattice.tokens[depth][candidate];
                mixed.push((token, probability, Some(candidate)));
            }
        }
        if let (Some(links), true) = (links, spine)
            && depth < links.len()
            && depth < policy.spine_links
        {
            let link = links[depth];
            let alpha = if lattice.is_some() { policy.alpha } else { 1.0 };
            for (_, probability, _) in &mut mixed {
                *probability *= 1.0 - alpha;
            }
            let probabilities = softmax(link.logits.iter().map(|v| f64::from(*v)));
            for (&token, probability) in link.tokens.iter().zip(probabilities) {
                if token == u32::MAX || token >= (1 << 31) {
                    continue;
                }
                let contribution = alpha * probability;
                if let Some(existing) = mixed.iter_mut().find(|(t, _, _)| *t == token) {
                    existing.1 += contribution;
                } else {
                    mixed.push((token, contribution, None));
                }
            }
        }
        // A value that is not a number is no probability; dropping it keeps
        // it from sorting first and crowding out real candidates.
        mixed.retain(|(_, probability, _)| probability.is_finite() && *probability > 0.0);
        // Stable: equal probabilities keep DFlash's order, then MTP's.
        mixed.sort_by(|a, b| b.1.total_cmp(&a.1));
        mixed.truncate(policy.branch);
        for (token, probability, candidate) in mixed {
            let path = log_chance + probability.ln();
            let on_spine = spine
                && links.is_some_and(|links| depth < links.len() && token == links[depth].pick);
            let item = HeapItem {
                log_chance: path,
                sequence: *sequence,
                parent,
                depth: depth as u32 + 1,
                token,
                pred: candidate,
                spine: on_spine,
            };
            *sequence += 1;
            heap.push(item);
        }
    }

    children(
        &mut heap,
        &mut sequence,
        lattice,
        links,
        policy,
        depth_max,
        None,
        0,
        Some(0),
        0.0,
        true,
    );
    while let Some(item) = heap.pop() {
        if nodes.len() >= policy.nodes {
            break;
        }
        let index = nodes.len();
        let chance = item.log_chance.exp().min(1.0);
        nodes.push(TreeNode {
            parent: item.parent,
            depth: item.depth,
            token: item.token,
            chance,
            log_chance: item.log_chance,
        });
        children(
            &mut heap,
            &mut sequence,
            lattice,
            links,
            policy,
            depth_max,
            Some(index),
            item.depth as usize,
            item.pred,
            item.log_chance,
            item.spine,
        );
    }
    DraftTree { nodes }
}

/// The first index of the largest value.
pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// The drafter on the CPU.
#[derive(Debug)]
pub struct Reference<'g> {
    pub c: Config,
    pub w: Weights<'g>,
    /// The layout of the device whose weight kernels' rounding of the activations the products
    /// take ([`product_like_device`]); exact f32 without one.
    pub rounds: Option<WeightLayout>,
    /// The layers a pass runs: all but in tests that compare a part of it.
    pub layers: usize,
}

impl<'g> Reference<'g> {
    pub fn new(c: Config, w: Weights<'g>) -> Self {
        let layers = c.n_layer;
        Self { c, w, rounds: None, layers }
    }

    /// The reference with the rounding of activations of a device that lays the matrices out in
    /// `layout`: what the drafter on the device computes up to the order of its sums.
    pub fn rounding(mut self, layout: WeightLayout) -> Self {
        self.rounds = Some(layout);
        self
    }

    fn mul(&self, m: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
        match self.rounds {
            Some(layout) => product_like_device(m, layout, x),
            None => product(m, x),
        }
    }

    /// Stores the cells of rows whose taps are `taps` (rows of
    /// [`Config::tap_values`]) at `positions`.
    pub fn inject(&self, cells: &mut Cells, taps: &[f32], positions: &[u32]) {
        let c = &self.c;
        cells.layers.resize_with(c.n_layer, HashMap::new);
        let mut g = self.mul(&self.w.fc, taps);
        rms_norm(&mut g, &self.w.fc_out_norm.values(), c.eps);
        for (l, lw) in self.w.layers.iter().enumerate() {
            let mut k = self.mul(&lw.k, &g);
            let v = self.mul(&lw.v, &g);
            let kv = c.n_head_kv * c.head_dim;
            rms_norm(&mut k, &lw.k_norm.values(), c.eps);
            for (r, &p) in positions.iter().enumerate() {
                let mut kr = k[r * kv..(r + 1) * kv].to_vec();
                rope(&mut kr, c.head_dim, p, c.rope_base);
                cells.layers[l].insert(p, (kr, v[r * kv..(r + 1) * kv].to_vec()));
            }
        }
    }

    /// The pass of a block at `position` (the newest token's) for a sequence
    /// whose stored cells are `cells`, of which positions below `from` are not
    /// valid. `rows` are the embeddings of the newest token and of the mask
    /// token; `head` gives the logits of the model's head for rows of hidden
    /// states, `head_tokens` the token of each of its columns (none: column
    /// `i` is token `i`).
    #[allow(clippy::too_many_arguments)]
    pub fn pass(
        &self,
        cells: &Cells,
        from: u32,
        position: u32,
        newest: u32,
        rows: (&[f32], &[f32]),
        head: &dyn Fn(&[f32]) -> Vec<f32>,
        head_tokens: Option<&[u32]>,
    ) -> Lattice {
        let c = &self.c;
        let (d, b) = (c.n_embd, c.block);
        let mut x = Vec::with_capacity(b * d);
        x.extend_from_slice(rows.0);
        for _ in 1..b {
            x.extend_from_slice(rows.1);
        }
        for (l, lw) in self.w.layers.iter().enumerate().take(self.layers) {
            x = self.layer(l, lw, cells, from, position, &x);
        }
        let mut h = x;
        rms_norm(&mut h, &self.w.output_norm.values(), c.eps);
        // Rows 1 to block - 1 have candidates.
        let drafted = &h[d..];
        let logits = head(drafted);
        let n_head = logits.len() / (b - 1);
        let gate = self.mul(&self.w.selector_hidden, drafted);
        let rank = c.selector_rank;
        let mut lattice = Lattice {
            tokens: Vec::new(),
            unary: Vec::new(),
            scores: Vec::new(),
            hidden: h.clone(),
        };
        let mut before: Vec<u32> = vec![newest];
        for j in 0..b - 1 {
            let row = &logits[j * n_head..(j + 1) * n_head];
            let mut order: Vec<usize> = (0..n_head).collect();
            // The largest first; equal logits by column.
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            order.truncate(c.top_k);
            let tokens: Vec<u32> =
                order.iter().map(|&col| head_tokens.map_or(col as u32, |t| t[col])).collect();
            let unary: Vec<f32> = order.iter().map(|&col| row[col]).collect();
            let g = &gate[j * rank..(j + 1) * rank];
            let successors: Vec<Vec<f32>> =
                tokens.iter().map(|t| table_row(&self.w.selector_successor, *t)).collect();
            let scores: Vec<Vec<f32>> = before
                .iter()
                .map(|p| {
                    let pred = table_row(&self.w.selector_predecessor, *p);
                    let cond: Vec<f32> = pred.iter().zip(g).map(|(a, b)| a * b).collect();
                    successors.iter().zip(&unary).map(|(s, u)| u + dot(s, &cond)).collect()
                })
                .collect();
            lattice.tokens.push(tokens.clone());
            lattice.unary.push(unary);
            lattice.scores.push(scores);
            before = tokens;
        }
        lattice
    }

    fn layer(
        &self,
        l: usize,
        lw: &LayerWeights<'_>,
        cells: &Cells,
        from: u32,
        position: u32,
        x: &[f32],
    ) -> Vec<f32> {
        let c = &self.c;
        let (b, hd) = (c.block, c.head_dim);
        let mut xn = x.to_vec();
        rms_norm(&mut xn, &lw.attn_norm.values(), c.eps);
        let dynamic = self.mul(&lw.attn_conv_proj, &xn);
        let base = lw.attn_conv_base.values();
        let xc = conv(c, &xn, &dynamic, &base, 0);
        let mut q = self.mul(&lw.q, &xc);
        let mut k = self.mul(&lw.k, &xc);
        let v = self.mul(&lw.v, &xc);
        rms_norm(&mut q, &lw.q_norm.values(), c.eps);
        rms_norm(&mut k, &lw.k_norm.values(), c.eps);
        let (qd, kv) = (c.n_head * hd, c.n_head_kv * hd);
        for r in 0..b {
            let p = position + r as u32;
            rope(&mut q[r * qd..(r + 1) * qd], hd, p, c.rope_base);
            rope(&mut k[r * kv..(r + 1) * kv], hd, p, c.rope_base);
        }
        // Attention: row r sees the stored cells of positions above
        // `position + r - window` (and from `from` on) and the rows of the
        // block: all of them, or those up to its own when it is causal.
        let group = c.n_head / c.n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();
        let empty = HashMap::new();
        let stored = cells.layers.get(l).unwrap_or(&empty);
        let mut o = vec![0f32; b * qd];
        for r in 0..b {
            let p = position as i64 + r as i64;
            let lo = (p - c.window as i64 + 1).max(i64::from(from)).max(0) as u32;
            for h in 0..c.n_head {
                let kh = h / group;
                let qh = &q[r * qd + h * hd..r * qd + (h + 1) * hd];
                let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
                for at in lo..position {
                    if let Some((kc, vc)) = stored.get(&at) {
                        keys.push((&kc[kh * hd..(kh + 1) * hd], &vc[kh * hd..(kh + 1) * hd]));
                    }
                }
                for j in 0..c.block_rows_seen(r) {
                    keys.push((
                        &k[j * kv + kh * hd..j * kv + (kh + 1) * hd],
                        &v[j * kv + kh * hd..j * kv + (kh + 1) * hd],
                    ));
                }
                let logits: Vec<f32> = keys.iter().map(|(kc, _)| dot(qh, kc) * scale).collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = logits.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = weights.iter().sum();
                let out = &mut o[r * qd + h * hd..r * qd + (h + 1) * hd];
                for ((_, vc), w) in keys.iter().zip(&weights) {
                    for (o, v) in out.iter_mut().zip(*vc) {
                        *o += w / sum * v;
                    }
                }
            }
        }
        let attn = self.mul(&lw.out, &o);
        let attn = conv(c, &attn, &dynamic, &base, 1);
        let ffn_in: Vec<f32> = attn.iter().zip(x).map(|(a, x)| a + x).collect();
        let mut fx = ffn_in.clone();
        rms_norm(&mut fx, &lw.ffn_norm.values(), c.eps);
        let fdynamic = self.mul(&lw.ffn_conv_proj, &fx);
        let fbase = lw.ffn_conv_base.values();
        let fx = conv(c, &fx, &fdynamic, &fbase, 0);
        let gate = self.mul(&lw.gate, &fx);
        let up = self.mul(&lw.up, &fx);
        let inner: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        let down = self.mul(&lw.down, &inner);
        let down = conv(c, &down, &fdynamic, &fbase, 1);
        down.iter().zip(&ffn_in).map(|(a, b)| a + b).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lattice with `tokens` per depth and selector rows shaped to match:
    /// `rows` gives each depth's score rows (the first depth has one).
    fn lattice(tokens: Vec<Vec<u32>>, unary: Vec<Vec<f32>>, rows: Vec<Vec<Vec<f32>>>) -> Lattice {
        Lattice { tokens, unary, scores: rows, hidden: Vec::new() }
    }

    #[test]
    fn the_tree_fills_best_first_with_parents_before_children() {
        // Depth 0: token 10 is best. Depth 1: after 10 token 21 is best, and
        // its path is likelier than the second root child.
        let l = lattice(
            vec![vec![10, 11, 12], vec![20, 21]],
            vec![vec![4.0, 2.0, 0.0], vec![0.0, 0.0]],
            vec![
                vec![vec![4.0, 2.0, 0.0]],
                vec![vec![-4.0, 4.0], vec![-4.0, -5.0], vec![-4.0, -5.0]],
            ],
        );
        let tree = l.tree(5);
        assert_eq!(tree.nodes.len(), 5);
        assert_eq!(tree.nodes[0].token, 10);
        assert_eq!(tree.nodes[0].parent, None);
        assert_eq!(tree.nodes[0].depth, 1);
        for (i, node) in tree.nodes.iter().enumerate() {
            if let Some(parent) = node.parent {
                assert!(parent < i, "node {i} has a later parent");
                assert_eq!(node.depth, tree.nodes[parent].depth + 1);
                assert!(node.chance <= tree.nodes[parent].chance + 1e-12);
            } else {
                assert_eq!(node.depth, 1);
            }
        }
        assert!(tree.nodes.windows(2).all(|w| w[0].chance >= w[1].chance - 1e-12));
        // The best child of 10 comes before the second root child if its path
        // is likelier; both have parents already in the tree.
        let child21 = tree.nodes.iter().find(|n| n.token == 21).unwrap();
        assert_eq!(child21.parent.map(|p| tree.nodes[p].token), Some(10));
        let root_children = tree.nodes.iter().filter(|n| n.parent.is_none()).count();
        assert!(root_children <= 5);
        // The raw policy keeps sixteen children a node; the default keeps at
        // most four.
        let wide = lattice(
            vec![vec![1, 2, 3, 4, 5, 6]],
            vec![vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0]],
            vec![vec![vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0]]],
        );
        assert_eq!(wide.tree(6).nodes.len(), 4);
        assert_eq!(wide.raw_tree(6).nodes.len(), 6);
    }

    #[test]
    fn the_chain_is_a_path_of_the_tree_and_is_accepted_along_the_text() {
        let l = lattice(
            vec![vec![10, 11, 12], vec![20, 21], vec![30, 31]],
            vec![vec![3.0, 2.0, 1.0], vec![2.0, 1.0], vec![2.0, 1.0]],
            vec![
                vec![vec![3.0, 2.0, 1.0]],
                vec![vec![3.0, 1.0], vec![0.0, 2.0], vec![-1.0, -2.0]],
                vec![vec![2.0, 0.0], vec![3.0, 0.0]],
            ],
        );
        let chain: Vec<u32> = l.chain().iter().map(|(t, _)| *t).collect();
        assert_eq!(chain, [10, 20, 30]);
        let tree = l.tree(6);
        assert_eq!(tree.accepted(&chain), chain.len());
        let path: Vec<u32> =
            tree.accepted_path(&chain).into_iter().map(|i| tree.nodes[i].token).collect();
        assert_eq!(path, chain);
        // A wrong second token stops the path there, even if the third
        // token is in the tree.
        assert_eq!(tree.accepted(&[10, 99, 30]), 1);
        assert_eq!(tree.accepted(&[99, 10]), 0);
    }

    #[test]
    fn mtp_links_mix_into_the_spine_of_a_tree() {
        let l = lattice(
            vec![vec![10, 11], vec![20, 21]],
            vec![vec![4.0, 2.0], vec![2.0, 1.0]],
            vec![vec![vec![4.0, 2.0]], vec![vec![2.0, 1.0], vec![0.0, 1.0]]],
        );
        let links = [
            MtpLink { tokens: &[40, 11], logits: &[5.0, 3.0], pick: 40 },
            MtpLink { tokens: &[50, 51], logits: &[4.0, 1.0], pick: 50 },
        ];
        // The MTP tree alone picks the link's best candidates, its own chain
        // first and the other candidates as siblings.
        let mtp = mtp_tree(&links, 4);
        assert_eq!(mtp.nodes[0].token, 40);
        assert_eq!(mtp.nodes[0].depth, 1);
        assert_eq!(mtp.nodes[1].token, 50);
        assert_eq!(mtp.nodes[1].parent, Some(0));
        assert_eq!(mtp.nodes[2].token, 11);
        // Mixed: the first link's MTP candidates join the spine; the second
        // link does not when only one link is asked for.
        let mixed = l.mixed_tree(&links, 8, 1);
        assert!(mixed.nodes.iter().any(|n| n.token == 40));
        assert!(mixed.nodes.iter().any(|n| n.token == 11));
        assert!(!mixed.nodes.iter().any(|n| n.token == 50));
        // The DFlash root token stays a root child and its chance is reduced
        // by the MTP mix.
        let plain = l.tree(1);
        let root10 = mixed.nodes.iter().find(|n| n.token == 10).unwrap();
        assert!(root10.chance < plain.nodes[0].chance);
        // A mixed tree without links is the DFlash tree there.
        let complete = l.mixed_tree(&links, 8, 2);
        assert!(complete.nodes.iter().any(|n| n.token == 50));
    }

    #[test]
    fn a_lattice_with_a_value_that_is_not_a_number_grows_no_bad_tree() {
        let l = lattice(vec![vec![10, 11]], vec![vec![f32::NAN, 1.0]], vec![vec![vec![0.0, 0.0]]]);
        let tree = l.tree(4);
        assert!(tree.nodes.is_empty(), "a NaN candidate made a node: {:?}", tree.nodes);
        // A NaN chance that reaches the heap is dropped, not sorted first.
        let mut links = MtpLink { tokens: &[1, 2], logits: &[f32::NAN, f32::NAN], pick: 1 };
        let tree = mtp_tree(&[links], 4);
        assert!(tree.nodes.is_empty(), "{:?}", tree.nodes);
        links.logits = &[1.0, 0.5];
        let tree = mtp_tree(&[links], 4);
        assert!(tree.nodes.iter().all(|n| n.chance.is_finite() && n.chance > 0.0));
    }
}
