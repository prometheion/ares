//! The runtime's LoRA scales and the chain key that keeps prompt-cache state apart by adapter
//! configuration.

use ares_api::{EngineError, LoraSelection};

use crate::model::LoraModel;

/// Hashes bytes into one word (FNV-1a), for the chain key.
fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The bits of a scale in the chain key: `0.0` and `-0.0` are the same scale.
fn scale_bits(scale: f32) -> u64 {
    if scale == 0.0 { u64::from(0.0f32.to_bits()) } else { u64::from(scale.to_bits()) }
}

/// The words that name a LoRA configuration in the prefix cache's chain: each adapter's file
/// fingerprint and the scale of every adapter, so two configurations never share state.
pub fn lora_key(info: Option<&LoraModel>, scales: &[f32]) -> Vec<u64> {
    let Some(info) = info else { return Vec::new() };
    let mut key = Vec::with_capacity(info.files.len() * 2);
    for (file, &scale) in info.files.iter().zip(scales) {
        key.push(hash(&file.fingerprint));
        key.push(scale_bits(scale));
    }
    key
}

/// Resolves a request's `lora` field (or the global scales when it names none) against the
/// model's adapters.
pub fn resolve(
    info: Option<&LoraModel>,
    global: &[f32],
    selection: Option<&[LoraSelection]>,
) -> Result<Vec<f32>, EngineError> {
    let count = info.map_or(0, |i| i.files.len());
    let Some(selection) = selection.filter(|s| !s.is_empty()) else {
        if count == 0 {
            return Ok(Vec::new());
        }
        if global.len() != count {
            return Err(EngineError::Internal(format!(
                "the global states of {count} LoRA adapters have {} scales",
                global.len()
            )));
        }
        return Ok(global.to_vec());
    };
    if count == 0 {
        return Err(EngineError::InvalidRequest(
            "lora: the model has no LoRA adapters loaded (start it with --lora)".into(),
        ));
    }
    let mut scales = vec![0.0f32; count];
    for item in selection {
        if item.id as usize >= count {
            return Err(EngineError::InvalidRequest(format!(
                "lora: adapter id {} does not exist; the model has {count} adapter(s) (ids 0 to {})",
                item.id,
                count - 1
            )));
        }
        if !item.scale.is_finite() {
            return Err(EngineError::InvalidRequest(format!(
                "lora: adapter {} has scale {}, which is not a finite number",
                item.id, item.scale
            )));
        }
        scales[item.id as usize] = item.scale;
    }
    Ok(scales)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LoraFile;
    use ares_api::LoraSelection;

    fn model(scales: &[f32]) -> LoraModel {
        LoraModel {
            files: scales
                .iter()
                .enumerate()
                .map(|(i, &initial_scale)| LoraFile {
                    path: format!("/adapters/{i}.gguf"),
                    fingerprint: format!("fingerprint-{i}").into_bytes(),
                    initial_scale,
                })
                .collect(),
        }
    }

    fn selection(entries: &[(u32, f32)]) -> Vec<LoraSelection> {
        entries.iter().map(|&(id, scale)| LoraSelection { id, scale }).collect()
    }

    #[test]
    fn a_selection_sets_the_named_adapters_and_zeroes_the_rest() {
        let info = model(&[1.0, 0.0, 0.5]);
        let global = [1.0, 0.0, 0.5];
        // No selection, or an empty array, takes the global scales.
        assert_eq!(resolve(Some(&info), &global, None).unwrap(), vec![1.0, 0.0, 0.5]);
        assert_eq!(resolve(Some(&info), &global, Some(&[])).unwrap(), vec![1.0, 0.0, 0.5]);
        // A selection names every adapter it wants applied; the others are zero.
        assert_eq!(
            resolve(Some(&info), &global, Some(&selection(&[(2, 0.25)]))).unwrap(),
            vec![0.0, 0.0, 0.25]
        );
        // Adapters the selection leaves out are off even when their global scale is not zero.
        assert_eq!(
            resolve(Some(&info), &global, Some(&selection(&[(0, -2.0), (1, 0.5)]))).unwrap(),
            vec![-2.0, 0.5, 0.0]
        );
        // A repeated id takes its last entry.
        assert_eq!(
            resolve(Some(&info), &global, Some(&selection(&[(0, 1.0), (0, 3.0)]))).unwrap(),
            vec![3.0, 0.0, 0.0]
        );
        // A model without adapters has no scales, and refuses a selection.
        assert_eq!(resolve(None, &[], None).unwrap(), Vec::<f32>::new());
        assert_eq!(resolve(None, &[], Some(&[])).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn a_bad_selection_names_what_is_wrong() {
        let info = model(&[1.0, 0.5]);
        let global = [1.0, 0.5];
        let error = resolve(Some(&info), &global, Some(&selection(&[(2, 1.0)]))).unwrap_err();
        assert!(matches!(error, EngineError::InvalidRequest(_)), "{error:?}");
        let text = error.to_string();
        assert!(text.contains("adapter id 2") && text.contains("2 adapter(s)"), "{text}");

        let error =
            resolve(Some(&info), &global, Some(&selection(&[(0, f32::INFINITY)]))).unwrap_err();
        assert!(matches!(error, EngineError::InvalidRequest(_)), "{error:?}");
        assert!(error.to_string().contains("not a finite number"), "{error}");

        let error = resolve(Some(&info), &global, Some(&selection(&[(0, f32::NAN)]))).unwrap_err();
        assert!(matches!(error, EngineError::InvalidRequest(_)), "{error:?}");

        let error = resolve(None, &[], Some(&selection(&[(0, 1.0)]))).unwrap_err();
        assert!(matches!(error, EngineError::InvalidRequest(_)), "{error:?}");
        assert!(error.to_string().contains("no LoRA adapters"), "{error}");

        // A global state that does not match the model's adapters is an engine fault.
        let error = resolve(Some(&info), &[1.0], None).unwrap_err();
        assert!(matches!(error, EngineError::Internal(_)), "{error:?}");
        assert!(error.to_string().contains("2 LoRA adapters"), "{error}");
    }

    #[test]
    fn the_chain_key_carries_every_fingerprint_and_scale() {
        assert!(lora_key(None, &[]).is_empty());
        let info = model(&[1.0, 0.5]);
        let key = lora_key(Some(&info), &[1.0, 0.5]);
        assert_eq!(key.len(), 4);
        // The same configuration gives the same key.
        assert_eq!(key, lora_key(Some(&info), &[1.0, 0.5]));
        // Any scale change gives another key, even one that swaps two scales.
        let scaled = lora_key(Some(&info), &[1.0, 0.25]);
        assert_ne!(key, scaled);
        assert_eq!(scaled.len(), 4);
        assert_eq!(key[1], scaled[1], "adapter 0 keeps its scale");
        assert_ne!(key[3], scaled[3], "adapter 1's scale changed");
        // Another adapter file gives another key.
        let mut other = info.clone();
        other.files[1].fingerprint = b"another-file".to_vec();
        assert_ne!(key, lora_key(Some(&other), &[1.0, 0.5]));
        // A file path alone is not part of the identity.
        let mut moved = info.clone();
        moved.files[0].path = "/somewhere/else.gguf".into();
        assert_eq!(key, lora_key(Some(&moved), &[1.0, 0.5]));
        // Zero has one sign in the key, and a starting scale is not in the fingerprint.
        assert_eq!(lora_key(Some(&info), &[0.0, 0.5]), lora_key(Some(&info), &[-0.0, 0.5]));
        let mut initial = info.clone();
        initial.files[0].initial_scale = 7.0;
        assert_eq!(key, lora_key(Some(&initial), &[1.0, 0.5]));
    }
}
