//! Models by name: what `--model`, `--quant` and `--models-dir` mean together, and where the files
//! of a model by name are. Looks at the disk alone; what may use the network is
//! `load::fetch`.

use std::path::PathBuf;

use ares_hub::{Dir, Kept, Named, Quant, table};

use crate::defaults::Conflict;
use crate::load::{LoadError, refuse};
use crate::plan::LoadOptions;

/// Whether `model` and `quant` hold together.
pub(crate) fn check(load: &LoadOptions) -> Result<(), Conflict> {
    let Some(quant) = &load.quant else { return Ok(()) };
    let flags = ["--quant", "--model"];
    match load.named {
        _ if load.model.as_os_str().is_empty() => Ok(()),
        None => Err(Conflict {
            flags,
            reason: format!(
                "quant = {quant} is for a model by name ({}), and model = {} is a file: the file \
                 is the quant",
                table::names(),
                load.model.display()
            ),
        }),
        Some(named) if named.quant(quant).is_none() => Err(Conflict {
            flags,
            reason: format!(
                "{} has no quant {quant}: there are {}",
                named.name,
                named.quant_names()
            ),
        }),
        Some(_) => Ok(()),
    }
}

/// The models directory of `options`.
pub(crate) fn dir(options: &LoadOptions) -> Result<Dir, LoadError> {
    if let Some(dir) = &options.models_dir {
        return Ok(Dir::new(dir));
    }
    let of = |name: &str| std::env::var_os(name).map(PathBuf::from);
    Dir::default_root(of("XDG_DATA_HOME"), of("HOME")).map(Dir::new).ok_or_else(|| {
        refuse(
            "models by name and drafters are kept in the models directory, and there is neither \
             XDG_DATA_HOME nor HOME to find it by: name one with --models-dir",
        )
    })
}

/// The quant of `named` that `options` ask for, or the one recommended before; `None`: neither.
pub(crate) fn quant(
    options: &LoadOptions,
    named: &'static Named,
    dir: &Dir,
) -> Result<Option<&'static Quant>, LoadError> {
    match &options.quant {
        Some(name) => named.quant(name).map(Some).ok_or_else(|| {
            let known = named.quant_names();
            refuse(format!("{} has no quant {name}: there are {known}", named.name))
        }),
        None => Ok(dir.recommended(named)),
    }
}

/// What of a model by name is still to be fetched or checked, in words; `None` for a model by path,
/// one whose files are ready, and one that cannot be fetched either (which the load then says).
pub(crate) fn missing(options: &LoadOptions) -> Option<String> {
    let named = options.named?;
    let dir = dir(options).ok()?;
    match quant(options, named, &dir).ok()? {
        Some(quant) if dir.has(named, quant) => None,
        Some(quant) => Some(format!(
            "{} {} ({} of {})",
            named.title,
            quant.name,
            ares_core::units::Bytes(quant.bytes()),
            named.source.repository
        )),
        None => Some(format!(
            "{} in the quant recommended for this machine (of {})",
            named.title, named.source.repository
        )),
    }
}

/// `options` with the path of the model by name they ask for. Refuses, with the files to place by
/// hand, what is not there.
pub(crate) fn resolve(options: &LoadOptions) -> Result<LoadOptions, LoadError> {
    let Some(named) = options.named else { return Ok(options.clone()) };
    let dir = dir(options)?;
    let Some(quant) = quant(options, named, &dir)? else {
        return Err(refuse(format!(
            "{} is not downloaded yet: name a quant with --quant ({}), or let the server fetch \
             the one it recommends",
            named.name,
            named.quant_names()
        )));
    };
    let absent = quant.files.iter().find(|file| dir.kept(&named.source, file) != Kept::Ready);
    if let Some(file) = absent {
        return Err(refuse(format!(
            "{} {} is not downloaded: {} is not there, or was not checked yet",
            named.name,
            quant.name,
            dir.path(&named.source, file).display()
        )));
    }
    let mut resolved = options.clone();
    resolved.model = dir.first(named, quant);
    resolved.name.get_or_insert_with(|| named.name.to_owned());
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{self, ModelOptions};
    use crate::preset::Presets;

    fn options(given: &[(&'static str, &str)]) -> ModelOptions {
        let mut model = ModelOptions::default();
        for (flag, value) in given {
            options::set(&mut model, flag, value).unwrap();
        }
        model
    }

    #[test]
    fn a_model_is_a_name_in_any_case_of_letters_or_a_path() {
        for name in ["qwen3.8-27b", "Qwen3.8-27B", "QWEN3.8-FLASH-NEXT"] {
            let load = options(&[("--model", name)]).load;
            assert!(
                load.named.is_some_and(|known| known.name.eq_ignore_ascii_case(name)),
                "{name}"
            );
        }
        for path in ["./qwen3.8-27b", "qwen3.8-27b.gguf", "/m/qwen3.8-27b", "qwen3.8", ""] {
            assert_eq!(options(&[("--model", path)]).load.named, None, "{path}");
        }
        // The later setting holds in full.
        let load = options(&[("--model", "qwen3.8-27b"), ("--model", "/m.gguf")]).load;
        assert_eq!(load.named, None);
    }

    #[test]
    fn a_model_by_name_has_its_name_as_its_id() {
        let presets = Presets::single(options(&[("--model", "Qwen3.8-27B")]));
        assert_eq!(presets.models[0].id, "qwen3.8-27b", "and not 'Qwen3', the stem of a file name");
        assert_eq!(presets.models[0].options.load.name.as_deref(), Some("qwen3.8-27b"));
    }

    #[test]
    fn a_quant_is_of_a_model_by_name_and_one_the_table_has() {
        let ok = |given: &[(&'static str, &str)]| options(given).check().map_err(|e| e.to_string());
        ok(&[("--model", "qwen3.8-27b"), ("--quant", "ud-q4_k_xl")]).unwrap();
        ok(&[("--quant", "UD-IQ2_XS"), ("--model", "qwen3.8-flash-next")]).unwrap();
        let error = ok(&[("--model", "/m.gguf"), ("--quant", "UD-Q4_K_XL")]).unwrap_err();
        assert!(error.contains("the file is the quant"), "{error}");
        let error = ok(&[("--model", "qwen3.8-27b"), ("--quant", "UD-Q9")]).unwrap_err();
        assert!(error.contains("has no quant UD-Q9: there are UD-IQ1_S, "), "{error}");
        // A quant of the other model.
        assert!(ok(&[("--model", "qwen3.8-27b"), ("--quant", "UD-Q2_0")]).is_err());
        for empty in [("--quant", " "), ("--models-dir", "")] {
            assert!(options::set(&mut ModelOptions::default(), empty.0, empty.1).is_err());
        }
    }

    #[test]
    fn a_preset_names_a_model_and_the_places_hold_as_for_every_option() {
        let exists = |_: &std::path::Path| false;
        let parse = |text: &str, given: &[(&'static str, String)]| {
            Presets::parse(text, std::path::Path::new("m.ini"), given, &exists)
        };
        let text = "[*]\nmodels-dir = /data/models\n[big]\nmodel = qwen3.8-flash-next\n\
                    quant = UD-IQ2_XS\n[small]\nmodel = qwen3.8-27b\n";
        let presets = parse(text, &[]).unwrap();
        let [big, small] = presets.models.as_slice() else { panic!("{presets:?}") };
        assert_eq!((big.id.as_str(), small.id.as_str()), ("big", "small"));
        assert_eq!(big.options.load.quant.as_deref(), Some("UD-IQ2_XS"));
        assert_eq!(small.options.load.quant, None);
        for model in [big, small] {
            assert!(model.options.load.named.is_some());
            assert_eq!(model.options.load.models_dir, Some(PathBuf::from("/data/models")));
        }
        let given = [("--models-dir", "/other".to_owned())];
        let presets = parse(text, &given).unwrap();
        assert_eq!(presets.models[0].options.load.models_dir, Some(PathBuf::from("/other")));

        let said = |text: &str| parse(text, &[]).unwrap_err().to_string();
        let error = said("[m]\nmodel = qwen3.8-27b\nquant = UD-Q9\n");
        assert!(error.starts_with("m.ini:3: [m]: qwen3.8-27b has no quant UD-Q9"), "{error}");
        let error = said("[m]\nmodel = qwen3.8-27B.gguf\n");
        assert!(error.contains("does not exist") && error.contains("qwen3.8-27b, "), "{error}");
        let error = said("[m]\nmodel = qwen3.8-27b\nhf-repo = unsloth/x\n");
        assert!(error.contains("'quant'"), "{error}");
    }

    #[test]
    fn the_default_directory_is_the_users_data_directory() {
        let root = |xdg: Option<&str>, home: Option<&str>| {
            Dir::default_root(xdg.map(PathBuf::from), home.map(PathBuf::from))
        };
        assert_eq!(root(Some("/x"), Some("/h")), Some(PathBuf::from("/x/ares/models")));
        assert_eq!(root(None, Some("/h")), Some(PathBuf::from("/h/.local/share/ares/models")));
        // A relative one is nobody's data directory.
        assert_eq!(root(Some("x"), Some("/h")), Some(PathBuf::from("/h/.local/share/ares/models")));
        assert_eq!(root(Some("x"), None), None);
        assert_eq!(root(None, Some("")), None);
    }

    #[test]
    fn the_kept_recommendation_is_taken_and_a_named_quant_goes_before_it() {
        let root = std::env::temp_dir().join(format!("ares-names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let text = root.to_str().unwrap().to_owned();
        let mut load = options(&[("--model", "qwen3.8-27b"), ("--models-dir", &text)]).load;
        let named = load.named.unwrap();
        let dir = dir(&load).unwrap();
        assert_eq!(quant(&load, named, &dir).unwrap(), None);
        assert!(missing(&load).unwrap().contains("recommended for this machine"));
        assert!(resolve(&load).unwrap_err().to_string().contains("not downloaded yet"));

        dir.keep_recommended(named, named.quant("UD-Q4_K_XL").unwrap(), "it fits").unwrap();
        assert_eq!(quant(&load, named, &dir).unwrap().unwrap().name, "UD-Q4_K_XL");
        let said = missing(&load).unwrap();
        assert!(said.contains("UD-Q4_K_XL (16.45 GiB of unsloth/Qwen3.8-27B-GGUF)"), "{said}");
        let error = resolve(&load).unwrap_err().to_string();
        assert!(error.contains("Qwen3.8-27B-UD-Q4_K_XL.gguf is not there"), "{error}");
        load.quant = Some("ud-iq1_s".to_owned());
        assert_eq!(quant(&load, named, &dir).unwrap().unwrap().name, "UD-IQ1_S");
        // A file nobody wrote for this: Ares recommends anew.
        load.quant = None;
        std::fs::write(dir.recommendation(named), "UD-Q9\n").unwrap();
        assert_eq!(quant(&load, named, &dir).unwrap(), None);
        std::fs::remove_dir_all(&root).unwrap();

        // A model by path is none of this.
        let load = options(&[("--model", "/m.gguf")]).load;
        assert_eq!(missing(&load), None);
        assert_eq!(resolve(&load).unwrap(), load);
    }
}
