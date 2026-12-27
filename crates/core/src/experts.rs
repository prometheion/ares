//! What the router and the experts of a mixture compute: the forms the models have, as values
//! every crate shares. The description of a model holds them, the kernels take them as arguments,
//! and the CPU's kernels and the references in the tests call the functions here.
//! (`docs/dev/architecture/expert-kinds.md`)

/// What a router makes of a logit: the number an expert ranks by and is weighed with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Score {
    /// `softmax(logit)` over all experts of the layer.
    #[default]
    Softmax,
    /// `1 / (1 + exp(-logit))`.
    Sigmoid,
    /// `sqrt(ln(1 + exp(logit)))`.
    SqrtSoftplus,
}

/// What a router's bias is added to. Either way it only chooses: the weights of the picks come
/// from the score without it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BiasOn {
    #[default]
    Score,
    Logit,
}

/// How a router picks and weighs:
///
/// ```text
/// p      = score(logit)
/// choice = p                without a bias
///        = p + bias         with a bias on the score
///        = logit + bias     with a bias on the logit
/// picks  = the experts with the largest choice, equal ones by the lower number
/// weight = p / max(sum of p over the picks, floor) * scale
/// ```
///
/// The bias itself is a tensor of the layer: its address says whether there is one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterForm {
    pub score: Score,
    pub bias_on: BiasOn,
    pub scale: f32,
    pub floor: f32,
}

impl RouterForm {
    /// A softmax, whose picks sum to 1.
    pub const PLAIN: Self =
        Self { score: Score::Softmax, bias_on: BiasOn::Score, scale: 1.0, floor: 1.0 / 16384.0 };

    /// The score as the kernels take it (`ARES_SCORE_*` in `kernels/expert_router.cuh`).
    pub fn score_code(&self) -> u32 {
        match self.score {
            Score::Softmax => 0,
            Score::Sigmoid => 1,
            Score::SqrtSoftplus => 2,
        }
    }

    /// Whether a bias is added to the logit, as the kernels take it.
    pub fn bias_on_logit(&self) -> u32 {
        u32::from(self.bias_on == BiasOn::Logit)
    }

    /// What is wrong with the numbers, if anything.
    pub fn problem(&self) -> Option<String> {
        if !(self.scale > 0.0 && self.scale.is_finite()) {
            return Some(format!("a router's scale of {}", self.scale));
        }
        // The kernels compute in f32: a floor below its normal numbers would be read as zero on
        // some devices, and a row whose scores are all zero would divide by it.
        if !(self.floor >= f32::MIN_POSITIVE && self.floor.is_finite()) {
            return Some(format!("a floor of {} under a router's sum", self.floor));
        }
        None
    }
}

/// The reference: what a row's logits come to by the rule above, computed in f64 and rounded.
impl RouterForm {
    /// What each expert is weighed with.
    pub fn scores(&self, logits: &[f32]) -> Vec<f32> {
        let largest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scaled = |l: f32| (f64::from(l) - f64::from(largest)).exp();
        let total: f64 = match self.score {
            Score::Softmax => logits.iter().map(|l| scaled(*l)).sum(),
            Score::Sigmoid | Score::SqrtSoftplus => 1.0,
        };
        let score = |l: f32| match self.score {
            Score::Softmax => scaled(l) / total,
            Score::Sigmoid => 1.0 / (1.0 + (-f64::from(l)).exp()),
            Score::SqrtSoftplus => {
                let x = f64::from(l);
                (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt()
            }
        };
        logits.iter().map(|l| score(*l) as f32).collect()
    }

    /// What each expert ranks by.
    pub fn choices(&self, logits: &[f32], scores: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let Some(bias) = bias else { return scores.to_vec() };
        let of = match self.bias_on {
            BiasOn::Score => scores,
            BiasOn::Logit => logits,
        };
        of.iter().zip(bias).map(|(v, b)| v + b).collect()
    }

    /// The `k` experts a row picks and their weights, the first choice first.
    pub fn picks(&self, scores: &[f32], choices: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut order: Vec<u32> = (0..choices.len() as u32).collect();
        let choice = |e: &u32| choices[*e as usize];
        order.sort_by(|a, b| choice(b).total_cmp(&choice(a)).then(a.cmp(b)));
        order.truncate(k);
        let sum: f64 = order.iter().map(|e| f64::from(scores[*e as usize])).sum();
        let weight = f64::from(self.scale) / sum.max(f64::from(self.floor));
        order.iter().map(|e| (*e, (f64::from(scores[*e as usize]) * weight) as f32)).collect()
    }
}

impl Default for RouterForm {
    fn default() -> Self {
        Self::PLAIN
    }
}

/// What an expert, a shared expert or a dense part makes of its products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    /// `silu(gate) * up`. With a clamp `c` the gate is cut from above and up on both sides:
    /// `silu(min(gate, c)) * max(-c, min(up, c))`.
    SwiGlu { clamp: Option<f32> },
    /// `max(0, bound * tanh(up / bound))^2`, of a part without a gate matrix.
    SquaredRelu { bound: f32 },
}

impl Activation {
    /// SwiGLU without a clamp.
    pub const PLAIN: Self = Self::SwiGlu { clamp: None };

    /// Whether the part has a gate matrix beside its up matrix.
    pub fn has_gate(&self) -> bool {
        matches!(self, Self::SwiGlu { .. })
    }

    /// The activation as the kernels take it (`ARES_ACT_*` in `kernels/expert_act.cuh`): which one,
    /// and its clamp or bound. No clamp is one that no value reaches.
    pub fn code(&self) -> (u32, f32) {
        match *self {
            Self::SwiGlu { clamp } => (0, clamp.unwrap_or(f32::INFINITY)),
            Self::SquaredRelu { bound } => (1, bound),
        }
    }

    /// The reference: the hidden values of the products of a pair of matrices, in f64. Gate and up
    /// give one value a row; the halves of an up without a gate (`a` the first) two, those of
    /// the second half behind those of the first.
    pub fn hidden(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        match *self {
            Self::SwiGlu { clamp } => {
                let c = f64::from(clamp.unwrap_or(f32::INFINITY));
                let silu = |x: f64| x / (1.0 + (-x).exp());
                a.iter().zip(b).map(|(g, u)| silu(g.min(c)) * u.max(-c).min(c)).collect()
            }
            Self::SquaredRelu { bound } => {
                let c = f64::from(bound);
                a.iter().chain(b).map(|u| (c * (u / c).tanh()).max(0.0).powi(2)).collect()
            }
        }
    }

    /// The hidden value of a row of gate and the row of up beside it.
    #[inline]
    pub fn of_pair(gate: f32, up: f32, clamp: f32) -> f32 {
        // Comparisons that a value that is no number passes as it is, unlike `min` and `max`.
        let g = if gate > clamp { clamp } else { gate };
        let u = if up > clamp { clamp } else { up };
        let u = if u < -clamp { -clamp } else { u };
        g / (1.0 + (-g).exp()) * u
    }

    /// The hidden value of a row of up alone.
    #[inline]
    pub fn squared_relu(up: f32, bound: f32) -> f32 {
        // Most values are not above zero (nine of ten in Mistral 5 Nano): they need no tangent. One
        // that is no number is not below zero either and stays one.
        if up <= 0.0 {
            return 0.0;
        }
        let bent = bound * (up / bound).tanh();
        bent * bent
    }

    /// What is wrong with the numbers, if anything.
    pub fn problem(&self) -> Option<String> {
        let (what, value) = match *self {
            Self::SwiGlu { clamp: None } => return None,
            Self::SwiGlu { clamp: Some(c) } => ("clamp", c),
            Self::SquaredRelu { bound } => ("bound", bound),
        };
        (!(value > 0.0 && value.is_finite())).then(|| format!("an activation's {what} of {value}"))
    }
}

impl Default for Activation {
    fn default() -> Self {
        Self::PLAIN
    }
}

/// What a layer's router and its routed experts compute, beside their sizes and types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertForm {
    pub router: RouterForm,
    pub activation: Activation,
    /// The width of the rows the router reads, where it is not the width the experts read.
    pub router_width: Option<u32>,
}

impl ExpertForm {
    /// A softmax router and SwiGLU experts that read the same rows.
    pub const PLAIN: Self =
        Self { router: RouterForm::PLAIN, activation: Activation::PLAIN, router_width: None };

    /// What is wrong with the numbers, if anything.
    pub fn problem(&self) -> Option<String> {
        self.router.problem().or_else(|| self.activation.problem())
    }
}

impl Default for ExpertForm {
    fn default() -> Self {
        Self::PLAIN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_swiglu_without_a_clamp_is_the_plain_formula() {
        let (code, clamp) = Activation::PLAIN.code();
        assert_eq!((code, clamp), (0, f32::INFINITY));
        for (g, u) in [(1.5f32, -2.0f32), (-30.0, 4.0), (1e30, 1e-3), (0.0, 7.0)] {
            let plain = g / (1.0 + (-g).exp()) * u;
            assert_eq!(Activation::of_pair(g, u, clamp).to_bits(), plain.to_bits());
        }
        assert!(Activation::of_pair(f32::NAN, 1.0, clamp).is_nan());
        assert!(Activation::of_pair(1.0, f32::NAN, clamp).is_nan());
    }

    #[test]
    fn a_clamp_cuts_the_gate_from_above_and_up_on_both_sides() {
        let silu = |x: f32| x / (1.0 + (-x).exp());
        assert_eq!(Activation::of_pair(12.0, 11.0, 10.0), silu(10.0) * 10.0);
        assert_eq!(Activation::of_pair(-12.0, -11.0, 10.0), silu(-12.0) * -10.0);
        assert!(Activation::of_pair(f32::NAN, 1.0, 10.0).is_nan());
        assert!(Activation::of_pair(1.0, f32::NAN, 10.0).is_nan());
    }

    #[test]
    fn a_squared_relu_bends_and_does_not_cut() {
        assert_eq!(Activation::squared_relu(-3.0, 16.0), 0.0);
        let half = Activation::squared_relu(8.0, 16.0);
        assert!((half - (16.0 * 0.5f32.tanh()).powi(2)).abs() < 1e-4 && half < 64.0);
        assert!(Activation::squared_relu(1e9, 16.0) <= 256.0);
        assert!(Activation::squared_relu(f32::NAN, 16.0).is_nan());
    }

    #[test]
    fn the_reference_of_the_hidden_values_agrees_with_the_kernels_functions() {
        let (a, b) = ([-3.0f64, 0.7, 12.0, 30.0], [2.0f64, -14.0, 0.3, 11.0]);
        for activation in [Activation::PLAIN, Activation::SwiGlu { clamp: Some(10.0) }] {
            let clamp = activation.code().1;
            for ((h, g), u) in activation.hidden(&a, &b).iter().zip(a).zip(b) {
                let got = f64::from(Activation::of_pair(g as f32, u as f32, clamp));
                assert!((got - h).abs() <= 1e-5 * h.abs(), "{activation:?}: {got} against {h}");
            }
        }
        let h = Activation::SquaredRelu { bound: 16.0 }.hidden(&a, &b);
        assert_eq!(h.len(), 8);
        for (h, u) in h.iter().zip(a.iter().chain(&b)) {
            let got = f64::from(Activation::squared_relu(*u as f32, 16.0));
            assert!((got - h).abs() <= 1e-5 * h.abs(), "{got} against {h}");
        }
    }

    #[test]
    fn a_bias_chooses_and_does_not_weigh() {
        let logits = [1.0f32, 0.5, 0.0, -0.5];
        let bias = [0.0f32, 0.0, 0.0, 9.0];
        for score in [Score::Softmax, Score::Sigmoid, Score::SqrtSoftplus] {
            for bias_on in [BiasOn::Score, BiasOn::Logit] {
                let form = RouterForm { score, bias_on, scale: 3.0, floor: 1e-20 };
                let scores = form.scores(&logits);
                let picks = form.picks(&scores, &form.choices(&logits, &scores, Some(&bias)), 2);
                assert_eq!(picks.iter().map(|p| p.0).collect::<Vec<_>>(), [3, 0]);
                let sum = scores[3] + scores[0];
                assert!((picks[0].1 - 3.0 * scores[3] / sum).abs() < 1e-6);
                let plain = form.picks(&scores, &form.choices(&logits, &scores, None), 2);
                assert_eq!(plain.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1]);
            }
        }
        // Below the floor the weights no longer come to the scale.
        let form = RouterForm { score: Score::Sigmoid, ..RouterForm::PLAIN };
        let scores = form.scores(&[-20.0, -21.0]);
        let sum: f32 = form.picks(&scores, &scores, 2).iter().map(|p| p.1).sum();
        assert!(sum < 1e-3);
    }

    #[test]
    fn numbers_no_kernel_can_take_are_named() {
        assert_eq!(ExpertForm::PLAIN.problem(), None);
        let router = |scale, floor| RouterForm { scale, floor, ..RouterForm::PLAIN }.problem();
        assert_eq!(router(3.16, 1e-20), None);
        assert!(router(0.0, 1e-20).is_some_and(|p| p.contains("scale")));
        assert!(router(1.0, 0.0).is_some_and(|p| p.contains("floor")));
        assert!(router(1.0, 1e-40).is_some_and(|p| p.contains("floor")));
        let clamp = Activation::SwiGlu { clamp: Some(f32::INFINITY) };
        assert!(clamp.problem().is_some_and(|p| p.contains("clamp")));
        assert!(Activation::SquaredRelu { bound: -1.0 }.problem().is_some());
    }
}
