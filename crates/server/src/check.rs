//! `ares --check-preset <FILE>`: what a start on a preset file would refuse, found without
//! starting anything.
//!
//! A manager that changes a preset must stop the server, start it on the new file and roll back
//! if it fails; most of those failures are known before a byte is loaded. This reads the file as
//! the server does ([`Presets::read_all`]: unknown keys, bad values, options that do not go
//! together, a missing model file, a taken id), and then opens the metadata of each model
//! ([`crate::load::check_model`]). It loads no tensor, opens no device and fetches nothing, so
//! it can run while another server holds the cards.

use std::path::Path;

use crate::preset::Presets;

/// Checks the preset file `file` with `given`, the options of a model that stand on the
/// command line. `Ok` with the number of models the server would offer, or every problem, one
/// line each: the file and line of one in the file, the section of one in a model's file.
pub fn check_preset(file: &Path, given: &[(&'static str, String)]) -> Result<usize, Vec<String>> {
    let (presets, mut problems) = match Presets::read_all(file, given) {
        Ok(presets) => (presets, Vec::new()),
        Err((presets, errors)) => (presets, errors.iter().map(ToString::to_string).collect()),
    };
    for preset in &presets.models {
        if let Err(error) = crate::load::check_model(&preset.options.load) {
            problems.push(format!("{}: [{}]: {error}", file.display(), preset.id));
        }
    }
    match problems.is_empty() {
        true => Ok(presets.models.len()),
        false => Err(problems),
    }
}
