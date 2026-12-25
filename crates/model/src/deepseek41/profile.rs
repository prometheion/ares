//! Initial expert profiles of `deepseek41`.
//!
//! [`from_maya`] converts Project Maya's raw little-endian `u32` count file
//! (`data/expert-profile-ds4.bin`, layer by layer, expert by expert) into
//! Ares's [`ExpertProfile`]: the same heat as `f32` values, under the key of
//! the model file. [`from_counts`] builds a profile from route counts of one
//! or more corpora, weighing every input the same and scaling every layer to
//! `tokens * top_k` picks, as Maya's `tools/ds4/profile.py make` does.
//!
//! Ported from Project Maya (<https://github.com/mw00/project-maya>,
//! tools/ds4/profile.py at commit
//! 58ad9406b09306780e809c23f8ec70463f398b73, MIT); see THIRD-PARTY-NOTICES.

use ares_runtime::expert_store::{ExpertProfile, ProfileKey};

/// The tokens' worth of picks each layer of [`from_counts`] is scaled to,
/// as Maya's `tools/ds4/profile.py` uses by default.
pub const TOKENS: u32 = 2048;

/// Why an expert profile could not be read or made.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// A Maya profile does not have exactly the bytes its geometry needs.
    #[error(
        "a Maya expert profile for {layers} layers of {experts} experts is {want} bytes, got {got}"
    )]
    Length { got: usize, want: usize, layers: usize, experts: usize },
    /// Route counts do not have the shape of the model's experts.
    #[error(
        "route counts have {layers} layers of {experts} experts, the profile needs {want_layers} \
         layers of {want_experts} experts"
    )]
    Shape { layers: usize, experts: usize, want_layers: usize, want_experts: usize },
    /// A heat array does not have a value for every layer and expert.
    #[error("a heat array has {got} values, the profile needs {want}")]
    HeatLength { got: usize, want: usize },
    /// A heat value is not a finite count.
    #[error("layer {layer}, expert {expert}: heat {value} is no finite non-negative count")]
    HeatValue { layer: usize, expert: usize, value: f32 },
}

/// The heat of a Maya profile's raw count bytes: little-endian `u32` values,
/// layer by layer, expert by expert.
pub fn maya_counts(bytes: &[u8], layers: usize, experts: usize) -> Result<Vec<f32>, ProfileError> {
    let want = layers.checked_mul(experts).and_then(|n| n.checked_mul(4)).unwrap_or(usize::MAX);
    if bytes.len() != want {
        return Err(ProfileError::Length { got: bytes.len(), want, layers, experts });
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|v| u32::from_le_bytes(*v) as f32).collect())
}

/// A profile made from `heat` for `key`, one value for every layer and
/// expert, in layer-major order.
pub fn from_heat(key: ProfileKey, heat: &[f32]) -> Result<ExpertProfile, ProfileError> {
    let (layers, experts) = (key.layers as usize, key.experts as usize);
    let want = layers * experts;
    if heat.len() != want {
        return Err(ProfileError::HeatLength { got: heat.len(), want });
    }
    let mut profile = ExpertProfile::new(key);
    for (layer, row) in heat.chunks_exact(experts).enumerate() {
        for (expert, &value) in row.iter().enumerate() {
            if !value.is_finite() || value < 0.0 {
                return Err(ProfileError::HeatValue { layer, expert, value });
            }
        }
        profile.layer_mut(layer).copy_from_slice(row);
    }
    Ok(profile)
}

/// Converts Maya's raw expert counts into the profile of `key`.
///
/// # Errors
///
/// The bytes do not have exactly `key.layers * key.experts` little-endian
/// `u32` values.
pub fn from_maya(key: ProfileKey, bytes: &[u8]) -> Result<ExpertProfile, ProfileError> {
    let heat = maya_counts(bytes, key.layers as usize, key.experts as usize)?;
    from_heat(key, &heat)
}

/// Builds a profile from the route counts of one or more inputs, each the
/// shape `[layer][expert]`. Every input weighs the same (its layer's counts
/// divided by their total); each layer is scaled to `tokens * top_k` picks,
/// and an expert used at all keeps at least one pick, as Maya's
/// `tools/ds4/profile.py make` does.
///
/// # Errors
///
/// An input does not have the shape `key.layers` by `key.experts`, or a heat
/// value is not finite.
pub fn from_counts(
    key: ProfileKey,
    inputs: &[Vec<Vec<u64>>],
    top_k: u32,
    tokens: u32,
) -> Result<ExpertProfile, ProfileError> {
    let (layers, experts) = (key.layers as usize, key.experts as usize);
    for input in inputs {
        let (got_layers, got_experts) = (input.len(), input.first().map_or(0, Vec::len));
        if got_layers != layers || input.iter().any(|row| row.len() != experts) {
            return Err(ProfileError::Shape {
                layers: got_layers,
                experts: got_experts,
                want_layers: layers,
                want_experts: experts,
            });
        }
    }
    let target = f64::from(tokens) * f64::from(top_k);
    let mut heat = vec![0.0f32; layers * experts];
    for layer in 0..layers {
        let mut acc = vec![0.0f64; experts];
        for input in inputs {
            let row = &input[layer];
            let total: u64 = row.iter().sum();
            if total > 0 {
                for (a, &count) in acc.iter_mut().zip(row) {
                    *a += count as f64 / total as f64;
                }
            }
        }
        let sum: f64 = acc.iter().sum();
        if sum > 0.0 {
            let row = &mut heat[layer * experts..(layer + 1) * experts];
            for (value, a) in row.iter_mut().zip(acc) {
                if a > 0.0 {
                    *value = (a / sum * target).round().max(1.0) as f32;
                }
            }
        }
    }
    from_heat(key, &heat)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn key(layers: u32, experts: u32) -> ProfileKey {
        ProfileKey::new(b"deepseek41 profile test", layers, experts)
    }

    #[test]
    fn maya_counts_convert_to_the_same_heat() {
        let key = key(2, 3);
        let counts: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let bytes: Vec<u8> = counts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let profile = from_maya(key, &bytes).unwrap();
        assert_eq!(profile.key(), &key);
        assert_eq!(profile.layer(0), &[0.0, 1.0, 2.0]);
        assert_eq!(profile.layer(1), &[3.0, 4.0, 5.0]);
        assert_eq!(profile.known(), 5);
        // It survives the profile's own bytes and checksum.
        let bytes = profile.to_bytes();
        assert_eq!(ExpertProfile::from_bytes(&bytes, &key).unwrap(), profile);
        // The wrong number of values is refused with the sizes.
        let error = from_maya(key, &bytes[..15]).unwrap_err().to_string();
        assert!(error.contains("24 bytes") && error.contains("got 15"), "{error}");
    }

    #[test]
    fn route_counts_weigh_inputs_equally_and_scale_each_layer() {
        let key = key(1, 2);
        // The first input has ten times the counts of the second; both route
        // nine tenths of their picks to expert 0.
        let first = vec![vec![90u64, 10]];
        let second = vec![vec![9u64, 1]];
        let profile = from_counts(key, &[first, second], 2, 4).unwrap();
        // Equal input weights: 0.9 / 0.1; scaled to 8 picks, rounded.
        assert_eq!(profile.layer(0), &[7.0, 1.0]);

        // A tiny share of a huge input keeps one pick, as Maya's profile does.
        let huge = vec![vec![100_000u64, 1]];
        let profile = from_counts(key, &[huge], 2, 4).unwrap();
        assert_eq!(profile.layer(0), &[8.0, 1.0]);

        let wrong = vec![vec![1u64, 2, 3]];
        let error = from_counts(key, &[wrong], 2, 4).unwrap_err().to_string();
        assert!(error.contains("1 layers of 3 experts"), "{error}");
    }

    #[test]
    fn the_shipped_profile_is_a_valid_ares_profile() {
        const BYTES: &[u8] = include_bytes!("../../../../data/expert-profile-ds4.bin");
        assert_eq!(BYTES.len(), 36 + 40 * 384 * 4 + 16);
        assert_eq!(
            format!("{:x}", Sha256::digest(BYTES)),
            "c6e9260f946a54617f56df91ff6547b945151c31a74488c9fb1a91833edefb25"
        );
        let mut fingerprint = [0u8; 16];
        fingerprint.copy_from_slice(&BYTES[20..36]);
        let key = ProfileKey { fingerprint, layers: 40, experts: 384 };
        let profile = ExpertProfile::from_bytes(BYTES, &key).expect("a valid profile");
        assert_eq!(profile.known(), 15276);
        assert_eq!(profile.layer(0)[0], 35.0);
        assert_eq!(profile.layer(0)[35], 209.0);
    }

    // The shipped profile was converted from Maya's counts with this key for
    // UD-IQ1_S; the test checks the conversion's arithmetic without a model.
    #[test]
    fn heat_round_trips_through_the_profile() {
        let key = key(40, 384);
        let mut heat = vec![0.0f32; 40 * 384];
        heat[0] = 35.0;
        heat[35] = 209.0;
        let profile = from_heat(key, &heat).unwrap();
        assert_eq!(profile.key().layers, 40);
        assert_eq!(profile.key().experts, 384);
        assert_eq!(profile.known(), 2);
        assert_eq!(profile.to_bytes().len(), 36 + 40 * 384 * 4 + 16);
    }
}
