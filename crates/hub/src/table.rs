//! The source table: every model Ares knows by name, the quants of it, and the files of each with
//! their size and sha256 at a pinned revision. Written by `tools/hub-table.py` (`sources.rs` and the
//! files under `data/`), which takes every value from Hugging Face; it changes with Ares's releases.
//!
//! The table also knows what is inside the files without having them: the metadata a model's
//! configuration is read from and every tensor's name, dimensions and type
//! ([`Named::header`]), so that the planner can say where a quant would go before it is fetched.

mod sources;

use ares_core::GgmlType;
use ares_core::ggml_type::ALL_TYPES;
use ares_core::units::align_up;

use crate::dir::sha256;

/// A model Ares knows by name.
#[derive(PartialEq, Eq)]
pub struct Named {
    /// What `--model` takes (`qwen3.8-27b`).
    pub name: &'static str,
    /// What people call it (`Qwen3.8 27B`).
    pub title: &'static str,
    /// The architecture its files declare.
    pub architecture: &'static str,
    /// The licence of the model itself.
    pub licence: Licence,
    /// Where its files are.
    pub source: Source,
    /// Its quants, from the smallest download to the largest.
    pub quants: &'static [Quant],
    /// The official MTP block, for the files that carry none, where the model has one. Its
    /// revision may be newer than the quants' (`source`).
    pub mtp: Option<Single>,
    /// Whether a load of this model, by name or by a file whose family matches it, may draft with
    /// the MTP block when `--drafters` is not given. Where the model is a mixture or has a DFlash
    /// drafter too ([`Named::dflash`]), its first load with a setup measures what drafts there
    /// (`ares-server`'s drafters). A file of the model that carries an older block ([`Named::older_mtp`], the
    /// quants of Qwen4 35B-A3B's revision 85a51187, which the table takes too) drafts with none
    /// by default. The quants of the table's revision carry the block of [`Named::mtp`] where it
    /// drafts by default (`tools/hub-table.py` checks it).
    pub mtp_by_default: bool,
    /// A norm of each MTP block older than [`Named::mtp`] that files of this model carried (the
    /// quants of the source's revisions before the block's), by which a file with such a block is
    /// told ([`Named::carries_older_block`]). Empty where there is no older block.
    pub older_mtp: &'static [Norm],
    /// The official DFlash drafter, where there is one whose makers state a licence: it is fetched
    /// for a load without `--drafters`, which measures whether it drafts. A drafter without a
    /// licence is not named here (RadixArk's of Qwen4 35B-A3B).
    pub dflash: Option<Single>,
    /// The model's image projector, fetched when `--mmproj` names this model at the
    /// model's source; none where the table fetches no projector.
    pub mmproj: Option<Single>,
    /// The n-gram table of the model in other precisions, files of their own: any quant takes
    /// one of them in place of its own table (`--ngram-table`). Empty where the model has none
    /// or no quant keeps the table apart ([`Quant::table`]).
    pub tables: &'static [Table],
    /// The norms that tell a file of this model from other models' files: a set for each version of
    /// the weights its quants are made of (Muse Glimmer's UD-Q4_K_XL is made of others than its
    /// other quants), one of which a file has whole.
    pub family: &'static [&'static [Norm]],
    /// The metadata and the tensors every quant has (`data/<name>.shape`).
    pub shape: &'static str,
    /// The tensors' types of every quant, in the order of the shape (`data/<name>.types`).
    pub types: &'static str,
}

/// Its name: the rest is the table.
impl std::fmt::Debug for Named {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Named({})", self.name)
    }
}

/// A licence, by its name and where its text is.
#[derive(Debug, PartialEq, Eq)]
pub struct Licence {
    pub name: &'static str,
    pub link: &'static str,
}

/// A repository on Hugging Face at one revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Source {
    pub repository: &'static str,
    pub revision: &'static str,
}

/// A quant of a model: the files it is made of, in their order.
#[derive(Debug, PartialEq, Eq)]
pub struct Quant {
    pub name: &'static str,
    pub files: &'static [File],
    /// Whether its last file holds only the n-gram table: a load that names another table
    /// (`--ngram-table`) does not fetch it.
    pub table: bool,
}

/// The n-gram table of a model in one precision, a file of its own ([`Named::tables`]).
#[derive(Debug, PartialEq, Eq)]
pub struct Table {
    /// The type its rows are stored in.
    pub ty: GgmlType,
    pub file: File,
}

/// One file of a repository.
#[derive(Debug, PartialEq, Eq)]
pub struct File {
    /// Its path in the repository, and under the repository's name in the models directory.
    pub path: &'static str,
    pub bytes: u64,
    /// The sha256 of its bytes, 64 hexadecimal digits.
    pub sha256: &'static str,
    /// The sha256s of the file of this path and size at older revisions of its source that a load
    /// takes as well ([`File::is`]): a download made before the table moved on to the revision
    /// stays good. Qwen4 35B-A3B's quants of 85a51187, whose MTP block is the older one.
    pub older: &'static [&'static str],
}

/// A file of its own: a drafter or a projector.
#[derive(Debug, PartialEq, Eq)]
pub struct Single {
    pub source: Source,
    pub file: File,
    /// The model's layers a DFlash drafter reads (`dflash.target_layers`), in its order; empty
    /// for an MTP block and a projector.
    pub target_layers: &'static [u32],
}

/// A tensor no quantizer touches, and the sha256 of its bytes in the files of one model.
#[derive(Debug, PartialEq, Eq)]
pub struct Norm {
    pub tensor: &'static str,
    pub sha256: &'static str,
}

/// Every model the table names.
pub fn models() -> &'static [Named] {
    sources::MODELS
}

/// The model of this name, in any case of letters.
pub fn named(name: &str) -> Option<&'static Named> {
    models().iter().find(|model| model.name.eq_ignore_ascii_case(name))
}

/// The model of the table that a file of `architecture` is of, whatever its quant and whoever made
/// it ([`Named::is_of`]).
pub fn family<'a>(
    architecture: &str,
    data: &dyn Fn(&str) -> Option<&'a [u8]>,
) -> Option<&'static Named> {
    models().iter().find(|model| model.is_of(architecture, data))
}

/// The names of the table as a sentence lists them: `qwen3.8-27b, qwen3.8-flash-next`.
pub fn names() -> String {
    models().iter().map(|model| model.name).collect::<Vec<_>>().join(", ")
}

impl Quant {
    /// The size of its download.
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    /// Its files but its own table, where it keeps that apart ([`Quant::table`]).
    pub fn body(&self) -> &'static [File] {
        match self.table {
            true => &self.files[..self.files.len() - 1],
            false => self.files,
        }
    }

    /// The file of its own n-gram table, where it keeps that apart.
    pub fn own_table(&self) -> Option<&'static File> {
        self.table.then(|| &self.files[self.files.len() - 1])
    }

    /// The size of what a load takes of it with `table` in place of its own table: all of it
    /// without one, its body and the table's file with a table of the model's list, its body
    /// alone with a file of the operator's.
    pub fn bytes_with(&self, table: TableChoice) -> u64 {
        match table {
            TableChoice::Own => self.bytes(),
            TableChoice::Listed(table) => {
                self.body().iter().map(|file| file.bytes).sum::<u64>() + table.file.bytes
            }
            TableChoice::Elsewhere => self.body().iter().map(|file| file.bytes).sum(),
        }
    }

    /// The files a load takes of it with `table`, in the order of the download.
    pub fn files_with(&self, table: TableChoice) -> Vec<&'static File> {
        match table {
            TableChoice::Own => self.files.iter().collect(),
            TableChoice::Listed(table) => self.body().iter().chain([&table.file]).collect(),
            TableChoice::Elsewhere => self.body().iter().collect(),
        }
    }
}

/// Which n-gram table a load takes of a quant ([`Quant::files_with`]).
#[derive(Debug, Clone, Copy)]
pub enum TableChoice {
    /// The quant's own.
    Own,
    /// One of the model's list ([`Named::tables`]), fetched.
    Listed(&'static Table),
    /// A file of the operator's.
    Elsewhere,
}

impl File {
    /// The first 12 digits of its sha256, as file names carry them.
    pub fn short(&self) -> &'static str {
        &self.sha256[..12]
    }

    /// Whether `sha256` is of this file: the table's, or one of its [`File::older`].
    pub fn is(&self, sha256: &str) -> bool {
        self.sha256 == sha256 || self.older.contains(&sha256)
    }
}

/// One tensor of a quant, as the header of its file says it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: &'static str,
    /// In ggml's order, the innermost dimension first.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
}

impl Tensor {
    pub fn bytes(&self) -> u64 {
        self.ty.bytes_for(self.dims.iter().product()).expect("a size the table's test has seen")
    }
}

/// The tensor of the n-gram table, in the files of the models that have one.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// The data of a file that is not what `tools/hub-table.py` writes: a mistake of the build.
const WRITTEN: &str = "the table's data is written by tools/hub-table.py";

impl Named {
    /// Whether a load without `--drafters` has a drafter to draft with.
    pub fn drafts_by_default(&self) -> bool {
        self.mtp_by_default || self.dflash.is_some()
    }

    /// Whether a file of `architecture` is of this model, by the bytes of the tensors no quantizer
    /// touches (`data`, of a tensor by its name). Every quant of the model is, and a finetune that
    /// left them; a finetune that trained them is not.
    pub fn is_of<'a>(&self, architecture: &str, data: &dyn Fn(&str) -> Option<&'a [u8]>) -> bool {
        let is = |norm: &Norm| data(norm.tensor).is_some_and(|data| sha256(data) == norm.sha256);
        let has = |set: &&[Norm]| !set.is_empty() && set.iter().all(is);
        self.architecture == architecture && self.family.iter().any(has)
    }

    /// Whether the MTP block of a file of this model (`data`, of a tensor by its name) is one of
    /// the older blocks of [`Named::older_mtp`]: a block the model's makers have since replaced.
    pub fn carries_older_block<'a>(&self, data: &dyn Fn(&str) -> Option<&'a [u8]>) -> bool {
        let is = |norm: &Norm| data(norm.tensor).is_some_and(|data| sha256(data) == norm.sha256);
        self.older_mtp.iter().any(is)
    }

    /// The quant of this name, in any case of letters.
    pub fn quant(&self, name: &str) -> Option<&'static Quant> {
        self.quants.iter().find(|quant| quant.name.eq_ignore_ascii_case(name))
    }

    /// The names of its quants as a sentence lists them.
    pub fn quant_names(&self) -> String {
        self.quants.iter().map(|quant| quant.name).collect::<Vec<_>>().join(", ")
    }

    /// The n-gram table of this type in the model's list ([`Named::tables`]).
    pub fn table(&self, ty: GgmlType) -> Option<&'static Table> {
        self.tables.iter().find(|table| table.ty == ty)
    }

    /// The types of the model's tables as a sentence lists them: `bf16, q8_0, q5_1, iq4_nl`.
    pub fn table_types(&self) -> String {
        self.tables.iter().map(|table| table.ty.name()).collect::<Vec<_>>().join(", ")
    }

    /// The tensors of `quant`, in the order of the shape: those of its file, or with `block` also
    /// those of the MTP block where the file has none, in Q4 (Q4_K, the small ones in F32) as a
    /// drafter fetched for it is kept.
    pub fn tensors(&self, quant: &Quant, block: bool) -> Vec<Tensor> {
        self.tensors_with(quant, block, None)
    }

    /// [`Named::tensors`] with the n-gram table (`per_layer_token_embd.weight`) of type `table`
    /// in place of the quant's own.
    pub fn tensors_with(&self, quant: &Quant, block: bool, table: Option<GgmlType>) -> Vec<Tensor> {
        let mut tensors = self.tensors_of(quant, block);
        if let Some(ty) = table {
            for tensor in tensors.iter_mut().filter(|tensor| tensor.name == NGRAM_TABLE) {
                tensor.ty = ty;
            }
        }
        tensors
    }

    fn tensors_of(&self, quant: &Quant, block: bool) -> Vec<Tensor> {
        let types = self
            .types
            .lines()
            .filter_map(|line| line.split_once(' '))
            .find(|(name, _)| *name == quant.name)
            .expect(WRITTEN)
            .1;
        let types = types.split(',').flat_map(|run| {
            let (ty, n) = run.split_once('*').unwrap_or((run, "1"));
            std::iter::repeat_n(ty, n.parse().expect(WRITTEN))
        });
        let shape = self.shape.lines().filter(|line| !line.starts_with(['#', '=']));
        shape
            .zip(types)
            .filter(|(_, ty)| block || *ty != "-")
            .map(|(line, ty)| {
                let (name, dims) = line.split_once(' ').expect(WRITTEN);
                let dims: Vec<u64> =
                    dims.split('x').map(|dim| dim.parse().expect(WRITTEN)).collect();
                let ty = match ty {
                    "-" if dims.len() > 1 => "Q4_K",
                    "-" => "F32",
                    ty => ty,
                };
                let known = ALL_TYPES.iter().find(|known| known.name().eq_ignore_ascii_case(ty));
                Tensor { name, dims, ty: *known.expect(WRITTEN) }
            })
            .collect()
    }

    /// The header of a GGUF file that holds `quant` whole: the metadata its configuration is read
    /// from and the directory of its tensors ([`Named::tensors`]), without a tokenizer and without
    /// data. The second value is the size of the file it would be the header of.
    pub fn header(&self, quant: &Quant, block: bool) -> (Vec<u8>, u64) {
        self.header_with(quant, block, None)
    }

    /// [`Named::header`] with the n-gram table of type `table` in place of the quant's own.
    pub fn header_with(
        &self,
        quant: &Quant,
        block: bool,
        table: Option<GgmlType>,
    ) -> (Vec<u8>, u64) {
        let tensors = self.tensors_with(quant, block, table);
        let blocks = |key: &str| format!("{}.{key}", self.architecture);
        // The 27B's smallest quants come without the MTP block, and their metadata says so.
        let nextn = blocks("nextn_predict_layers");
        let count = blocks("block_count");
        let meta: Vec<(&str, &str, &str)> = self
            .shape
            .lines()
            .filter_map(|line| line.strip_prefix("= "))
            .map(|line| {
                let (key, rest) = line.split_once(' ').expect(WRITTEN);
                let (kind, value) = rest.split_once(' ').expect(WRITTEN);
                (key, kind, value)
            })
            .collect();
        let number = |key: &str| {
            let found = meta.iter().find(|(known, _, _)| *known == key);
            found.and_then(|(_, _, value)| value.parse::<u64>().ok())
        };
        let declared = number(&count).expect(WRITTEN);
        let block = |n: u64| format!("blk.{n}.");
        let carries = |n: u64| tensors.iter().any(|tensor| tensor.name.starts_with(&block(n)));
        let dropped = if carries(declared - 1) { 0 } else { number(&nextn).unwrap_or(0) };

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (key, kind, value) in &meta {
            put_text(&mut out, key);
            match *kind {
                "str" => {
                    put_u32(&mut out, 8);
                    put_text(&mut out, value);
                }
                "bool" => {
                    put_u32(&mut out, 7);
                    out.push(u8::from(*value == "true"));
                }
                "uint" => {
                    let mut value: u64 = value.parse().expect(WRITTEN);
                    if *key == count || *key == nextn {
                        value -= dropped;
                    }
                    put_u32(&mut out, 4);
                    put_u32(&mut out, u32::try_from(value).expect(WRITTEN));
                }
                "float" => {
                    let bits = value.strip_prefix("0x").expect(WRITTEN);
                    put_u32(&mut out, 6);
                    put_u32(&mut out, u32::from_str_radix(bits, 16).expect(WRITTEN));
                }
                "uints" => {
                    let values: Vec<u64> =
                        value.split(',').map(|value| value.parse().expect(WRITTEN)).collect();
                    put_u32(&mut out, 9);
                    put_u32(&mut out, 10);
                    put_u64(&mut out, values.len() as u64);
                    for value in values {
                        put_u64(&mut out, value);
                    }
                }
                "bools" => {
                    let values: Vec<bool> = value.split(',').map(|value| value == "true").collect();
                    put_u32(&mut out, 9);
                    put_u32(&mut out, 7);
                    put_u64(&mut out, values.len() as u64);
                    out.extend(values.into_iter().map(u8::from));
                }
                _ => panic!("{WRITTEN}"),
            }
        }
        const ALIGNMENT: u64 = 32;
        let aligned = |n: u64| align_up(n, ALIGNMENT).expect("a size the table's test has seen");
        let mut offset = 0;
        for tensor in &tensors {
            put_text(&mut out, tensor.name);
            put_u32(&mut out, tensor.dims.len() as u32);
            for dim in &tensor.dims {
                put_u64(&mut out, *dim);
            }
            put_u32(&mut out, tensor.ty.id());
            put_u64(&mut out, offset);
            offset = aligned(offset + tensor.bytes());
        }
        let data = aligned(out.len() as u64);
        out.resize(data as usize, 0);
        (out, data + offset)
    }
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    put_u64(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}
