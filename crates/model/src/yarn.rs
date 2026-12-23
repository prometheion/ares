//! YaRN: rotary positions scaled for a context longer than the one a model was
//! trained to (#344). Every model whose rotary embedding reads positions takes
//! its angles from here, so the CPU references and the devices scale them alike.
//!
//! Each rotated pair turns by `position * freq_base^(-2 i / dim)`. YaRN divides
//! that angle by the factor for the pairs of low frequency, which would see
//! more turns than they were trained on, keeps it for the pairs of high
//! frequency, which turn many times within the trained context already, and
//! blends between the two over the pairs in between. Cosine and sine are then
//! multiplied by a magnitude, which scales the attention's logits by its square.
//!
//! Ported from ggml (<https://github.com/ggml-org/llama.cpp>, MIT), commit
//! 71cc0a444e7dd81c600c660a3a863158bc7e2ddf: `rope_yarn_ramp` and `rope_yarn` of
//! `ggml/src/ggml-cpu/ops.cpp` (themselves from
//! <https://github.com/jquesnelle/yarn>, MIT), `ggml_rope_yarn_corr_dim(s)` of
//! `ggml/src/ggml.c`, with the bounds truncated as ggml's default is, and the
//! magnitude as `src/llama-context.cpp` and `get_yarn_attn_factor` of
//! `src/llama-model.cpp` set it. The arithmetic is in `f64`, as the references'
//! angles are.

use crate::files::{FileError, Keys};

/// The keys of a file's rotary scaling, which every architecture with rotary
/// positions reads ([`Yarn::from_keys`]).
pub(crate) const KEYS: &[&str] = &[
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scaling.original_context_length",
    "rope.scaling.finetuned",
    "rope.scaling.attn_factor",
    "rope.scaling.yarn_ext_factor",
    "rope.scaling.yarn_attn_factor",
    "rope.scaling.yarn_beta_fast",
    "rope.scaling.yarn_beta_slow",
];

/// How a model's rotary positions are scaled past its trained context: the
/// keys `rope.scaling.*` of llama.cpp's files, with llama.cpp's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    /// How many times the trained context the positions reach
    /// (`rope.scaling.factor`); more than 1.
    pub factor: f32,
    /// The context the model was trained to (`rope.scaling.original_context_length`,
    /// else the file's `context_length`).
    pub original_context: u32,
    /// The number of turns over the trained context below which a pair is
    /// interpolated whole (`rope.scaling.yarn_beta_fast`, 32).
    pub beta_fast: f32,
    /// The number of turns above which a pair keeps its angle whole
    /// (`rope.scaling.yarn_beta_slow`, 1).
    pub beta_slow: f32,
    /// How much of the blend toward the trained angles is taken
    /// (`rope.scaling.yarn_ext_factor`, 1); 0 interpolates every pair.
    pub ext_factor: f32,
    /// The magnitude when `ext_factor` is 0 (`rope.scaling.yarn_attn_factor`, 1).
    pub attn_factor: f32,
    /// A further factor of the magnitude (`rope.scaling.attn_factor`, 1).
    pub rope_attn_factor: f32,
    /// DeepSeek's `mscale_all_dim` (llama.cpp's `rope.scaling.yarn_log_multiplier`, which it
    /// reads for none of the architectures Ares runs: a file with it is refused for an
    /// unknown key). 0 for none.
    pub log_multiplier: f32,
}

impl Yarn {
    /// YaRN by `factor` for a model trained to `original_context`, with
    /// llama.cpp's defaults for the rest.
    pub fn new(factor: f32, original_context: u32) -> Self {
        Self {
            factor,
            original_context,
            beta_fast: 32.0,
            beta_slow: 1.0,
            ext_factor: 1.0,
            attn_factor: 1.0,
            rope_attn_factor: 1.0,
            log_multiplier: 0.0,
        }
    }

    /// The scaling a file's keys set (`rope.scaling.*`), `None` when they set
    /// none: no `rope.scaling.type`, the type `none`, or a factor of 1. `trained`
    /// is the file's `context_length`, the trained context when the file names
    /// no other. A type other than `yarn` is refused by name.
    pub(crate) fn from_keys(keys: &Keys, trained: usize) -> Result<Option<Self>, FileError> {
        let Some(kind) = keys.get("rope.scaling.type") else {
            // llama.cpp takes a scaling without a type as linear, which Ares does not do.
            if let Some(key) = KEYS.iter().find(|key| keys.get(key).is_some()) {
                return Err(keys.bad(
                    key,
                    "is given without rope.scaling.type, which llama.cpp takes as linear \
                     scaling; Ares scales rotary positions by yarn only",
                ));
            }
            return Ok(None);
        };
        match kind.as_str() {
            Some("none") => return Ok(None),
            Some("yarn") => {}
            _ => {
                return Err(keys.bad(
                    "rope.scaling.type",
                    format!("is {kind}; Ares scales rotary positions by yarn only"),
                ));
            }
        }
        let factor = keys.float("rope.scaling.factor")?;
        if factor == 1.0 {
            return Ok(None);
        }
        if factor < 1.0 {
            return Err(keys.bad("rope.scaling.factor", format!("is {factor}, less than 1")));
        }
        let original = match keys.get("rope.scaling.original_context_length") {
            None => trained,
            Some(_) => keys.uint("rope.scaling.original_context_length")?,
        };
        let original_context = u32::try_from(original).map_err(|_| {
            keys.bad("rope.scaling.original_context_length", "is more than a 32-bit context")
        })?;
        let mut yarn = Self::new(factor, original_context);
        let optional = |suffix: &str, into: &mut f32, may_be_zero: bool| {
            let Some(value) = keys.get(suffix) else { return Ok(()) };
            match value.as_f64() {
                Some(x) if x.is_finite() && (x > 0.0 || may_be_zero && x == 0.0) => {
                    *into = x as f32;
                    Ok(())
                }
                _ => Err(keys.bad(suffix, format!("is {value}, not a positive float"))),
            }
        };
        optional("rope.scaling.yarn_beta_fast", &mut yarn.beta_fast, false)?;
        optional("rope.scaling.yarn_beta_slow", &mut yarn.beta_slow, false)?;
        optional("rope.scaling.yarn_ext_factor", &mut yarn.ext_factor, true)?;
        if yarn.ext_factor > 1.0 {
            return Err(keys.bad(
                "rope.scaling.yarn_ext_factor",
                format!("is {}, more than 1", yarn.ext_factor),
            ));
        }
        optional("rope.scaling.yarn_attn_factor", &mut yarn.attn_factor, false)?;
        optional("rope.scaling.attn_factor", &mut yarn.rope_attn_factor, false)?;
        Ok(Some(yarn))
    }

    /// The scaling a load gives a model trained to `trained` tokens, whose file
    /// names none, when one sequence may hold `longest`: none up to the trained
    /// length, and past it YaRN by the ratio rounded up to a power of two (a
    /// million tokens over 262 144 trained: 4).
    pub fn for_context(longest: u32, trained: u32) -> Option<Self> {
        if trained == 0 || longest <= trained {
            return None;
        }
        Some(Self::new(longest.div_ceil(trained).next_power_of_two() as f32, trained))
    }

    /// The first and last pair over which the angles blend, for `dim` rotated
    /// values and the frequency base `freq_base` (`ggml_rope_yarn_corr_dims`).
    pub fn correction(&self, dim: usize, freq_base: f32) -> [f64; 2] {
        let corr = |turns: f32| {
            let n =
                f64::from(self.original_context) / (f64::from(turns) * 2.0 * std::f64::consts::PI);
            dim as f64 * n.ln() / (2.0 * f64::from(freq_base).ln())
        };
        let start = corr(self.beta_fast).floor();
        let end = corr(self.beta_slow).ceil();
        [start.max(0.0), end.min(dim as f64 - 1.0)]
    }

    /// What cosine and sine are multiplied by: llama.cpp's `yarn_attn_factor`
    /// times the magnitude `rope_yarn` adds.
    pub fn magnitude(&self) -> f64 {
        let factor = f64::from(self.factor);
        let mscale = |m: f64| if factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 };
        if self.ext_factor == 0.0 {
            return f64::from(self.attn_factor) * f64::from(self.rope_attn_factor);
        }
        let yarn = if self.log_multiplier != 0.0 {
            mscale(1.0) / mscale(f64::from(self.log_multiplier))
        } else {
            mscale(1.0)
        };
        // llama-context.cpp divides the attention factor by `1 + 0.1 ln factor`,
        // which rope_yarn multiplies back: the two cancel.
        yarn * f64::from(self.rope_attn_factor)
    }

    /// The angle of pair `i` whose unscaled angle is `angle`, with the
    /// correction bounds `correction` ([`Yarn::correction`]).
    pub fn angle(&self, angle: f64, i: usize, correction: [f64; 2]) -> f64 {
        let interpolated = angle / f64::from(self.factor);
        if self.ext_factor == 0.0 {
            return interpolated;
        }
        let [low, high] = correction;
        let y = (i as f64 - low) / (high - low).max(0.001);
        let mix = (1.0 - y.clamp(0.0, 1.0)) * f64::from(self.ext_factor);
        interpolated * (1.0 - mix) + angle * mix
    }
}

impl Yarn {
    /// The scaling as the devices' rotary table takes it, for `dim` rotated
    /// values and the frequency base `freq_base`.
    pub fn device(&self, dim: usize, freq_base: f32) -> ares_gpu::RopeYarn {
        let [low, high] = self.correction(dim, freq_base);
        ares_gpu::RopeYarn {
            factor: self.factor,
            low: low as u32,
            high: high as u32,
            keep: self.ext_factor,
            magnitude: self.magnitude() as f32,
        }
    }
}

/// The longest sequence a model whose file gives the context `trained` is served
/// with, when one request may hold `wanted`:
/// - with the file's own scaling `file`, what it reaches (its factor times its
///   original context), at least the file's context;
/// - for a model whose positions a load may scale (`scalable`: some layer
///   rotates its positions without a window) and `wanted` past the file's
///   context, that times the factor [`Yarn::for_context`] chooses;
/// - else the file's context.
pub fn served_context(trained: u32, file: Option<Yarn>, scalable: bool, wanted: u32) -> u32 {
    if let Some(file) = file {
        let reach = f64::from(file.factor) * f64::from(file.original_context);
        return trained.max(reach.min(f64::from(u32::MAX)) as u32);
    }
    match Yarn::for_context(wanted, trained) {
        Some(yarn) if scalable => trained.saturating_mul(yarn.factor as u32),
        _ => trained,
    }
}

/// The scaling a model is served with: the file's, else, for a model whose
/// positions a load may scale (`scalable`), the one a load gives it when a
/// sequence may hold `longest` ([`Yarn::for_context`]).
pub fn served(file: Option<Yarn>, scalable: bool, longest: u32, trained: u32) -> Option<Yarn> {
    file.or_else(|| Yarn::for_context(longest, trained).filter(|_| scalable))
}

/// `(cos, sin)` of the unscaled angle `angle` of pair `i`, scaled by `yarn`
/// when the model has it; `correction` is `yarn`'s ([`Yarn::correction`]).
pub fn rotation(yarn: Option<&Yarn>, angle: f64, i: usize, correction: [f64; 2]) -> (f64, f64) {
    match yarn {
        None => (angle.cos(), angle.sin()),
        Some(yarn) => {
            let angle = yarn.angle(angle, i, correction);
            let magnitude = yarn.magnitude();
            (angle.cos() * magnitude, angle.sin() * magnitude)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ggml's `rope_yarn` and `ggml_rope_yarn_corr_dims` as written there, in
    /// `f32`, with the factors llama.cpp gives them: what the port is held to.
    fn ggml(yarn: &Yarn, dim: usize, freq_base: f32, position: f32, i0: usize) -> (f32, f32) {
        let corr_dim = |rot: f32| {
            dim as f32 * (yarn.original_context as f32 / (rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let corr = [
            corr_dim(yarn.beta_fast).floor().max(0.0),
            corr_dim(yarn.beta_slow).ceil().min(dim as f32 - 1.0),
        ];
        let freq_scale = 1.0 / yarn.factor;
        // llama-context.cpp: the attention factor, then divided by what rope_yarn adds.
        let get_mscale =
            |scale: f32, m: f32| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
        let mut attn = if yarn.ext_factor == 0.0 {
            yarn.attn_factor
        } else if yarn.log_multiplier != 0.0 {
            get_mscale(yarn.factor, 1.0) / get_mscale(yarn.factor, yarn.log_multiplier)
        } else {
            get_mscale(yarn.factor, 1.0)
        };
        if yarn.ext_factor != 0.0 {
            attn *= 1.0 / (1.0 + 0.1 * yarn.factor.ln());
        }
        attn *= yarn.rope_attn_factor;
        // rope_yarn.
        let theta_extrap = position * freq_base.powf(-2.0 * (i0 / 2) as f32 / dim as f32);
        let theta_interp = freq_scale * theta_extrap;
        let mut theta = theta_interp;
        let mut mscale = attn;
        if yarn.ext_factor != 0.0 {
            let y = ((i0 / 2) as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
            let ramp_mix = (1.0 - y.clamp(0.0, 1.0)) * yarn.ext_factor;
            theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        (theta.cos() * mscale, theta.sin() * mscale)
    }

    fn ours(yarn: &Yarn, dim: usize, freq_base: f32, position: f64, i: usize) -> (f64, f64) {
        let angle = position * f64::from(freq_base).powf(-2.0 * i as f64 / dim as f64);
        rotation(Some(yarn), angle, i, yarn.correction(dim, freq_base))
    }

    /// Every pair of a rotary embedding of 64 rotated values and base 10 000 000
    /// (Qwen4-35B-A3B's), trained to 262 144 tokens as Flash-Next and Qwen3.8 27B
    /// are (Qwen4-35B-A3B's files say 1 048 576), at positions past that, by
    /// factors 2 and 4, with llama.cpp's defaults and with the other factors
    /// set: the same angles and magnitude as ggml's, to `f32`'s precision.
    #[test]
    fn the_angles_are_ggmls() {
        let mut variants = Vec::new();
        for factor in [2.0, 4.0] {
            let base = Yarn::new(factor, 262_144);
            variants.push(base);
            variants.push(Yarn { ext_factor: 0.0, attn_factor: 0.9, ..base });
            variants.push(Yarn { beta_fast: 16.0, beta_slow: 2.0, ext_factor: 0.5, ..base });
            variants.push(Yarn { rope_attn_factor: 1.2, log_multiplier: 0.707, ..base });
        }
        for yarn in &variants {
            for position in [0.0f64, 1.0, 300_000.0, 524_287.0, 1_000_000.0] {
                for i in 0..32 {
                    let (cos, sin) = ours(yarn, 64, 1e7, position, i);
                    let (c, s) = ggml(yarn, 64, 1e7, position as f32, 2 * i);
                    // f32 angles of a million turns keep about 1e-7 of the angle.
                    let slack = 1e-6 + 2e-7 * position * 1e7f64.powf(-2.0 * i as f64 / 64.0);
                    assert!(
                        (cos - f64::from(c)).abs() < slack && (sin - f64::from(s)).abs() < slack,
                        "{yarn:?} at {position}, pair {i}: ({cos}, {sin}) against ggml's ({c}, {s})"
                    );
                }
            }
        }
    }

    /// Past the trained context the factor is the ratio rounded up to a power of
    /// two, and the served context that factor times the trained one; a file's
    /// own scaling keeps the file's context.
    #[test]
    fn a_context_past_the_trained_one_takes_the_next_power_of_two() {
        let trained = 262_144;
        assert_eq!(Yarn::for_context(trained, trained), None);
        assert_eq!(Yarn::for_context(1, trained), None);
        for (longest, factor) in
            [(trained + 1, 2.0), (524_288, 2.0), (524_289, 4.0), (1 << 20, 4.0)]
        {
            assert_eq!(Yarn::for_context(longest, trained), Some(Yarn::new(factor, trained)));
            assert_eq!(served_context(trained, None, true, longest), trained * factor as u32);
            // Positions a load may not scale keep the file's context.
            assert_eq!(served_context(trained, None, false, longest), trained);
        }
        assert_eq!(served_context(trained, None, true, 100_000), trained);
        // A file's own scaling reaches its factor times its original context, and
        // never less than the file's context.
        let file = Yarn::new(4.0, 32_768);
        assert_eq!(served_context(32_768, Some(file), true, 1 << 20), 131_072);
        assert_eq!(served_context(131_072, Some(file), true, 1 << 20), 131_072);
        assert_eq!(served_context(trained, Some(file), true, 1 << 20), trained);
        assert_eq!(served(Some(file), true, 1 << 20, trained), Some(file));
        assert_eq!(served(Some(file), false, 1 << 20, trained), Some(file));
        assert_eq!(served(None, true, 1 << 20, trained), Some(Yarn::new(4.0, trained)));
        assert_eq!(served(None, false, 1 << 20, trained), None);
        assert_eq!(served(None, true, trained, trained), None);
    }

    /// The pairs of high frequency keep their angles, those of low frequency
    /// are divided by the factor, and every pair is scaled by `1 + 0.1 ln 4`.
    #[test]
    fn high_frequencies_keep_their_angles_and_low_ones_are_interpolated() {
        let yarn = Yarn::new(4.0, 262_144);
        let [low, high] = yarn.correction(64, 1e7);
        assert!(0.0 < low && low < high && high < 31.0, "{low} {high}");
        let magnitude = 1.0 + 0.1 * 4f64.ln();
        assert!((yarn.magnitude() - magnitude).abs() < 1e-12);
        let first = ours(&yarn, 64, 1e7, 1000.0, 0);
        assert!((first.0 - 1000f64.cos() * magnitude).abs() < 1e-9);
        let angle = 1000.0 * 1e7f64.powf(-2.0 * 31.0 / 64.0);
        let last = ours(&yarn, 64, 1e7, 1000.0, 31);
        assert!((last.1 - (angle / 4.0).sin() * magnitude).abs() < 1e-12);
        // No YaRN: the plain rotation.
        assert_eq!(rotation(None, 0.5, 3, [0.0, 0.0]), (0.5f64.cos(), 0.5f64.sin()));
    }
}
