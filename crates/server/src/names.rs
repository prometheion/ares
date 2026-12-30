//! Models by name: what `--model`, `--quant` and `--models-dir` mean together, and where the files
//! of a model by name are. Looks at the disk alone; what may use the network is
//! `load::fetch`.

use std::path::PathBuf;

use ares_hub::{Dir, Kept, Named, Quant, Single, TableChoice, table};

use crate::defaults::Conflict;
use crate::load::{LoadError, refuse};
use crate::plan::{LoadOptions, NgramTable};

/// Whether `model` and `quant` hold together, and `model` and a table by type.
pub(crate) fn check(load: &LoadOptions) -> Result<(), Conflict> {
    check_table(load)?;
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

/// Whether a table by type (`--ngram-table q8_0`) is one the model by name has.
fn check_table(load: &LoadOptions) -> Result<(), Conflict> {
    let Some(NgramTable::Type(ty)) = &load.ngram_table else { return Ok(()) };
    let flags = ["--ngram-table", "--model"];
    match load.named {
        _ if load.model.as_os_str().is_empty() => Ok(()),
        None => Err(Conflict {
            flags,
            reason: format!(
                "ngram-table = {ty} is a table of a model by name ({}), and model = {} is a \
                 file: name the file of the table",
                table::names(),
                load.model.display()
            ),
        }),
        Some(named) if named.table(*ty).is_none() && named.tables.is_empty() => Err(Conflict {
            flags,
            reason: format!("{} has no n-gram table of its own to replace", named.name),
        }),
        Some(named) if named.table(*ty).is_none() => Err(Conflict {
            flags,
            reason: format!(
                "{} has no n-gram table of type {ty}: there are {}",
                named.name,
                named.table_types()
            ),
        }),
        Some(_) => Ok(()),
    }
}

/// Which n-gram table a load of `named` takes of its quant: the quant's own, the model's table
/// of a type (fetched), or a file of the operator's.
pub(crate) fn table_choice(options: &LoadOptions, named: &'static Named) -> TableChoice {
    match &options.ngram_table {
        None => TableChoice::Own,
        Some(NgramTable::File(_)) => TableChoice::Elsewhere,
        Some(NgramTable::Type(ty)) => match named.table(*ty) {
            Some(table) => TableChoice::Listed(table),
            None => TableChoice::Own,
        },
    }
}

/// The type of the n-gram table that replaces the quant's own, for a plan of what a load would be
/// before the model's files are there: that of a table by type, or the type of the file `options`
/// name when it can be read (a file that cannot is refused by the load).
pub(crate) fn table_type(options: &LoadOptions) -> Option<ares_core::GgmlType> {
    match options.ngram_table.as_ref()? {
        NgramTable::Type(ty) => Some(*ty),
        NgramTable::File(path) => {
            let file = ares_gguf::Gguf::open_alone(path).ok()?;
            Some(file.tensor(ares_model::pipeline::shape::Lookup::TABLE)?.ty)
        }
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

/// The model and its image projector that `--mmproj` names by model name, or `None` when
/// `--mmproj` names a file. The projector of another model than the one `--model` names is
/// refused here, before anything is fetched.
pub(crate) fn named_mmproj(
    options: &LoadOptions,
) -> Result<Option<(&'static Named, &'static Single)>, LoadError> {
    let Some(path) = &options.mmproj else { return Ok(None) };
    let Some(text) = path.to_str() else { return Ok(None) };
    let named = options
        .named
        .filter(|named| named.name.eq_ignore_ascii_case(text))
        .or_else(|| table::named(text));
    let Some(named) = named else { return Ok(None) };
    if let Some(model) = options.named.filter(|model| model.name != named.name) {
        return Err(refuse(format!(
            "--mmproj {text}: it is the projector of {}, and the model is {}",
            named.title, model.title
        )));
    }
    match &named.mmproj {
        Some(single) => Ok(Some((named, single))),
        None => Err(refuse(format!(
            "--mmproj {text}: the table has no image projector of {}; name the file",
            named.title
        ))),
    }
}

/// Refuses the projector `--mmproj` names by model name where the model's `architecture` says it
/// is another model's.
pub(crate) fn projector_fits(options: &LoadOptions, architecture: &str) -> Result<(), LoadError> {
    match named_mmproj(options)? {
        Some((named, _)) if named.architecture != architecture => Err(refuse(format!(
            "--mmproj {}: it is the projector of {} ({}), and the model file is of {architecture}",
            named.name, named.title, named.architecture
        ))),
        _ => Ok(()),
    }
}

/// What of a model by name is still to be fetched or checked, in words; `None` for a model by path,
/// one whose files are ready, and one that cannot be fetched either (which the load then says).
pub(crate) fn missing(options: &LoadOptions) -> Option<String> {
    model_missing(options).or_else(|| projector_missing(options))
}

/// What of the model by name's files is still to be fetched or checked.
pub(crate) fn model_missing(options: &LoadOptions) -> Option<String> {
    let named = options.named?;
    let dir = dir(options).ok()?;
    match quant(options, named, &dir).ok()? {
        Some(quant) => {
            let files = quant.files_with(table_choice(options, named));
            if dir.has_files(&named.source, &files) {
                return None;
            }
            let bytes = quant.bytes_with(table_choice(options, named));
            Some(format!(
                "{} {} ({} of {})",
                named.title,
                quant.name,
                ares_core::units::Bytes(bytes),
                named.source.repository
            ))
        }
        None => Some(format!(
            "{} in the quant recommended for this machine (of {})",
            named.title, named.source.repository
        )),
    }
}

/// The image projector `--mmproj` names by model name, where it is still to be fetched or
/// checked.
pub(crate) fn projector_missing(options: &LoadOptions) -> Option<String> {
    let (named, single) = named_mmproj(options).ok()??;
    let dir = dir(options).ok()?;
    if dir.kept(&single.source, &single.file) == Kept::Ready {
        return None;
    }
    Some(format!(
        "{}'s projector {} ({} of {})",
        named.title,
        single.file.path,
        ares_core::units::Bytes(single.file.bytes),
        single.source.repository
    ))
}

/// `options` with the path of the model by name they ask for. Refuses, with the files to place by
/// hand, what is not there.
pub(crate) fn resolve(options: &LoadOptions) -> Result<LoadOptions, LoadError> {
    let mut resolved = options.clone();
    if let Some(named) = options.named {
        let dir = dir(options)?;
        let Some(quant) = quant(options, named, &dir)? else {
            return Err(refuse(format!(
                "{} is not downloaded yet: name a quant with --quant ({}), or let the server fetch \
                 the one it recommends",
                named.name,
                named.quant_names()
            )));
        };
        let choice = table_choice(options, named);
        let files = quant.files_with(choice);
        let absent = files.iter().find(|file| dir.kept(&named.source, file) != Kept::Ready);
        if let Some(file) = absent {
            return Err(refuse(format!(
                "{} {} is not downloaded: {} is not there, or was not checked yet",
                named.name,
                quant.name,
                dir.path(&named.source, file).display()
            )));
        }
        resolved.model = dir.first(named, quant);
        if let TableChoice::Listed(table) = choice {
            resolved.ngram_table = Some(NgramTable::File(dir.path(&named.source, &table.file)));
        }
        resolved.name.get_or_insert_with(|| named.name.to_owned());
    }
    if let Some((named, single)) = named_mmproj(options)? {
        let dir = dir(options)?;
        let path = dir.path(&single.source, &single.file);
        if dir.kept(&single.source, &single.file) != Kept::Ready {
            return Err(refuse(format!(
                "--mmproj {} is not downloaded: {} is not there, or was not checked yet",
                named.name,
                path.display()
            )));
        }
        resolved.mmproj = Some(path);
    }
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

    #[test]
    fn a_projector_by_name_is_the_table_s_file_of_a_model_that_has_one() {
        let root = std::env::temp_dir().join(format!("ares-names-mmproj-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let text = root.to_str().unwrap().to_owned();
        let load = options(&[
            ("--model", "mistral-5-nano"),
            ("--mmproj", "mistral-5-nano"),
            ("--models-dir", &text),
        ])
        .load;
        let (named, single) = named_mmproj(&load).unwrap().unwrap();
        assert_eq!(named.name, "mistral-5-nano");
        assert_eq!(single.file.path, "mmproj-BF16.gguf");
        assert_eq!(single.file.bytes, 3_375_479_264);
        // A model whose projector the table does not fetch is refused by name.
        let no = options(&[
            ("--model", "qwen3.8-27b"),
            ("--mmproj", "qwen3.8-27b"),
            ("--models-dir", &text),
        ])
        .load;
        let error = named_mmproj(&no).unwrap_err().to_string();
        assert!(error.contains("no image projector of Qwen3.8 27B"), "{error}");
        // Another model's is refused with both names.
        let other = options(&[
            ("--model", "qwen3.8-27b"),
            ("--mmproj", "mistral-5-nano"),
            ("--models-dir", &text),
        ])
        .load;
        let error = named_mmproj(&other).unwrap_err().to_string();
        assert!(error.contains("Mistral 5 Nano") && error.contains("Qwen3.8 27B"), "{error}");
        // A path is no name: it is left to the load.
        let file = options(&[("--mmproj", &format!("{text}/mmproj.gguf"))]).load;
        assert_eq!(named_mmproj(&file).unwrap(), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_table_by_type_is_one_the_model_by_name_has_and_comes_in_place_of_the_quants_own() {
        let ok = |given: &[(&'static str, &str)]| options(given).check().map_err(|e| e.to_string());
        ok(&[("--model", "qwen4-35b-a3b"), ("--ngram-table", "Q8_0")]).unwrap();
        // A file is a table for any model: whether the model has an n-gram table is for the load.
        ok(&[("--model", "qwen3.8-27b"), ("--ngram-table", "/t/table.gguf_file")]).unwrap();
        ok(&[("--model", "/m.gguf"), ("--ngram-table", "/t/table.gguf_file")]).unwrap();
        let error = ok(&[("--model", "qwen3.8-27b"), ("--ngram-table", "q8_0")]).unwrap_err();
        assert!(error.contains("qwen3.8-27b has no n-gram table of its own"), "{error}");
        let error = ok(&[("--model", "/m.gguf"), ("--ngram-table", "bf16")]).unwrap_err();
        assert!(error.contains("name the file of the table"), "{error}");
        assert!(options::set(&mut ModelOptions::default(), "--ngram-table", " ").is_err());

        let root = std::env::temp_dir().join(format!("ares-names-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let text = root.to_str().unwrap().to_owned();
        let given =
            [("--model", "qwen4-35b-a3b"), ("--models-dir", &text), ("--quant", "UD-Q4_K_XL")];
        let own = options(&given).load;
        let named = own.named.unwrap();
        let quant = named.quant("UD-Q4_K_XL").unwrap();
        let by_type = options(&[given.as_slice(), &[("--ngram-table", "q8_0")]].concat()).load;
        let elsewhere =
            options(&[given.as_slice(), &[("--ngram-table", "/t/t.gguf")]].concat()).load;
        let (own_files, listed, apart) = (
            quant.files_with(table_choice(&own, named)),
            quant.files_with(table_choice(&by_type, named)),
            quant.files_with(table_choice(&elsewhere, named)),
        );
        // The quant's own table is its last file, and a table by type is a file of the model's list.
        assert_eq!(own_files.len(), 2);
        assert_eq!(&apart[..], &own_files[..1], "a file of the operator's is not fetched");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0], own_files[0]);
        let table = named.table(ares_core::GgmlType::Q8_0).unwrap();
        assert_eq!(listed[1], &table.file);
        assert_ne!(listed[1], own_files[1], "another file than the quant's own table");
        assert_eq!(
            quant.bytes_with(table_choice(&by_type, named)),
            own_files[0].bytes + table.file.bytes
        );
        assert_eq!(quant.bytes_with(table_choice(&elsewhere, named)), own_files[0].bytes);
        assert_eq!(table_type(&by_type), Some(ares_core::GgmlType::Q8_0));
        assert_eq!(table_type(&own), None);
        // What is missing is the quant without its own table, and the table by type.
        let said = missing(&by_type).unwrap();
        assert!(said.contains("UD-Q4_K_XL"), "{said}");
        let error = resolve(&by_type).unwrap_err().to_string();
        assert!(error.contains("UD-Q4_K_XL-00001-of-00002.gguf is not there"), "{error}");
        // With the files there (their markers are what says so), nothing is missing, and the
        // table by type is a file at its place in the models directory.
        let dir = dir(&by_type).unwrap();
        for file in [listed[0], listed[1]] {
            let path = dir.path(&named.source, file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, vec![0u8; 1]).unwrap();
        }
        // Not checked yet: they are still to be looked at by a fetch.
        assert!(missing(&by_type).is_some());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
