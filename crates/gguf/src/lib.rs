//! Reader for GGUF model files.
//!
//! A model is opened once and mapped into memory. Opening validates the whole
//! header (every key, every array, every tensor's bounds), so later accessors
//! cannot fail and return plain borrowed data. Tensor data is never copied:
//! [`Gguf::data`] is a slice of the mapping, and [`TensorInfo`] also carries
//! the absolute file offset for readers that bypass the page cache
//! (direct I/O streaming from SSD).
//!
//! Split models (`name-00001-of-00003.gguf`) are opened as one [`Gguf`]: the
//! metadata comes from the first part and the tensor directory spans all
//! parts.

mod builder;
mod error;
mod value;
mod writer;

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

use ares_core::GgmlType;
use ares_core::units::align_up;
use memmap2::{Mmap, MmapOptions};

pub use builder::GgufBuilder;
pub use error::{Error, Result};
pub use value::{Array, ArrayIter, Value, ValueType};
pub use writer::{Planned, Writer};

/// The most dimensions a tensor can have (ggml's `GGML_MAX_DIMS`).
pub const MAX_DIMS: usize = 4;

const DEFAULT_ALIGNMENT: u64 = 32;

/// The shape of a tensor in ggml order: `dims()[0]` is the innermost
/// dimension. A weight matrix that maps `n_in` inputs to `n_out` outputs has
/// dims `[n_in, n_out]`, so one row of quantized blocks spans `dims()[0]`
/// values.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dims {
    len: u8,
    dims: [u64; MAX_DIMS],
}

/// The dimensions of a tensor without the trailing 1s some GGUF writers pad a tensor's shape to
/// four dimensions with, keeping at least one dimension (as llama.cpp compares tensor dims).
pub fn trimmed_dims(dims: &[u64]) -> &[u64] {
    trimmed_dims_keeping(dims, 1)
}

/// [`trimmed_dims`] that keeps at least `keep` dimensions: a table of rows is two dimensions
/// (`[width, rows]`) also when it has one row, so `[n, 1]` and `[n, 1, 1, 1]` are the same table
/// and `[n]` is none. The trailing 1s past `keep` are trimmed all the same.
pub fn trimmed_dims_keeping(mut dims: &[u64], keep: usize) -> &[u64] {
    while dims.len() > keep.max(1) && dims[dims.len() - 1] == 1 {
        dims = &dims[..dims.len() - 1];
    }
    dims
}

#[cfg(test)]
mod trimmed_dims_tests {
    use super::*;

    #[test]
    fn trailing_ones_go_but_one_dimension_stays() {
        assert_eq!(trimmed_dims(&[6656, 202048, 1, 1]), [6656, 202048]);
        assert_eq!(trimmed_dims(&[6656, 1, 1, 1]), [6656]);
        assert_eq!(trimmed_dims(&[1, 1]), [1]);
        assert_eq!(trimmed_dims(&[1, 6656]), [1, 6656], "a leading 1 is a dimension");
        assert_ne!(trimmed_dims(&[1, 6656]), trimmed_dims(&[6656]), "[1, n] is not [n]");
    }

    #[test]
    fn a_table_keeps_its_two_dimensions() {
        // The same one-row table, written plain or padded.
        assert_eq!(trimmed_dims_keeping(&[45, 1], 2), [45, 1]);
        assert_eq!(trimmed_dims_keeping(&[45, 1, 1, 1], 2), [45, 1]);
        assert_eq!(trimmed_dims_keeping(&[45, 2, 1, 1], 2), [45, 2]);
        // A vector is no table, padded or not; a table of three dimensions is none either.
        assert_eq!(trimmed_dims_keeping(&[45, 1, 1, 1], 2).len(), 2);
        assert_eq!(trimmed_dims_keeping(&[45], 2), [45]);
        assert_eq!(trimmed_dims_keeping(&[45, 2, 3, 1], 2), [45, 2, 3]);
    }
}

impl Dims {
    pub fn new(dims: &[u64]) -> Option<Self> {
        if dims.len() > MAX_DIMS {
            return None;
        }
        let mut out = [1u64; MAX_DIMS];
        out[..dims.len()].copy_from_slice(dims);
        Some(Self { len: dims.len() as u8, dims: out })
    }

    pub fn as_slice(&self) -> &[u64] {
        &self.dims[..usize::from(self.len)]
    }

    /// Dimension `i`, or 1 past the last dimension.
    pub fn get(&self, i: usize) -> u64 {
        self.dims.get(i).copied().unwrap_or(1)
    }

    /// The number of values, or `None` on overflow.
    pub fn n_values(&self) -> Option<u64> {
        self.as_slice().iter().try_fold(1u64, |acc, d| acc.checked_mul(*d))
    }
}

impl std::fmt::Debug for Dims {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_slice())
    }
}

/// One entry of the tensor directory.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Dims,
    pub ty: GgmlType,
    /// Which part of a split model holds the data (0 for a single file).
    pub part: u16,
    /// Offset of the data from the start of that part's file.
    pub offset: u64,
    /// Size of the data in bytes.
    pub size: u64,
}

struct Part {
    path: PathBuf,
    map: Mmap,
}

struct MetaEntry {
    key: String,
    ty: ValueType,
    range: Range<usize>,
}

/// An opened GGUF model.
pub struct Gguf {
    parts: Vec<Part>,
    version: u32,
    alignment: u64,
    meta: Vec<MetaEntry>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    /// Made from a header alone ([`Gguf::hollow`]).
    hollow: bool,
    /// The file whose tensors replaced those of the model's own ([`Gguf::open_replacing`]).
    replacing: Option<Replacing>,
}

/// A file of tensors that stand in place of the model's own, and the names it may carry.
#[derive(Clone)]
struct Replacing {
    path: PathBuf,
    names: Vec<String>,
}

impl std::fmt::Debug for Gguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gguf")
            .field("path", &self.parts[0].path)
            .field("parts", &self.parts.len())
            .field("version", &self.version)
            .field("metadata", &self.meta.len())
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl Gguf {
    /// Opens a model. `path` may be a single file or any part of a split
    /// model; the other parts are found next to it.
    ///
    /// The files are mapped read-only and must not be truncated or rewritten
    /// while the model is open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_inner(path.as_ref(), None)
    }

    /// Opens exactly the file `path`, as a model of its own whatever its name says of a split:
    /// the other parts of a split model are not looked for. For what is read from one file of a
    /// set, such as a table file ([`Gguf::open_replacing`]).
    pub fn open_alone(path: impl AsRef<Path>) -> Result<Self> {
        Self::of_first(map_file(path.as_ref())?)
    }

    /// Opens a model whose tensors `names` come from the file `other` (a GGUF of its own, not a
    /// part of the split: its metadata is not read and its name need not say anything). The
    /// model's own tensors of these names are left out, also one that `other` does not hold; a
    /// part of the model that holds no other is not opened, and may be missing. `other` may hold these tensors and no
    /// others, and at least one of them.
    ///
    /// The files are mapped read-only and must not be truncated or rewritten while the model is
    /// open ([`Gguf::open`]).
    pub fn open_replacing(
        path: impl AsRef<Path>,
        other: impl AsRef<Path>,
        names: &[&str],
    ) -> Result<Self> {
        let replacing = Replacing {
            path: other.as_ref().to_owned(),
            names: names.iter().map(|name| (*name).to_owned()).collect(),
        };
        Self::open_inner(path.as_ref(), Some(replacing))
    }

    /// The same model opened again, as it was opened, with its own mappings.
    pub fn reopen(&self) -> Result<Self> {
        match &self.replacing {
            Some(r) => {
                let names: Vec<&str> = r.names.iter().map(String::as_str).collect();
                Self::open_replacing(self.path(0), &r.path, &names)
            }
            None => Self::open(self.path(0)),
        }
    }

    /// The file whose tensors replaced the model's own ([`Gguf::open_replacing`]).
    pub fn replacing(&self) -> Option<&Path> {
        self.replacing.as_ref().map(|r| r.path.as_path())
    }

    fn open_inner(path: &Path, replacing: Option<Replacing>) -> Result<Self> {
        let first = match split_name(path) {
            Some(split) if split.part != 1 => split.path_of(1),
            _ => path.to_owned(),
        };

        let mut gguf = Self::of_first(map_file(&first)?)?;
        // The file of the replacing tensors is read first: what it holds says which parts of the
        // model are not needed.
        // It is part 1 of what is opened, right behind the model's first part.
        let other = match &replacing {
            Some(r) => {
                let (part, tensors) = open_replacement(r, 1)?;
                gguf.parts.push(part);
                Some(tensors)
            }
            None => None,
        };
        let replaced = |tensors: &[TensorInfo]| {
            !tensors.is_empty()
                && replacing
                    .as_ref()
                    .is_some_and(|r| tensors.iter().all(|t| r.names.contains(&t.name)))
        };

        let count = gguf.u64("split.count").unwrap_or(0);
        if count > 1 {
            let count = u32::try_from(count)
                .map_err(|_| invalid(&first, format!("split.count {count} is not plausible")))?;
            let split = split_name(&first).filter(|s| s.count == count).ok_or_else(|| {
                invalid(
                    &first,
                    format!(
                        "the file says it is part of a model split in {count}, \
                         but its name does not end in -00001-of-{count:05}.gguf"
                    ),
                )
            })?;
            for part in 2..=count {
                let expected = split.path_of(part);
                if !expected.is_file() {
                    // What replaces a part's tensors may stand for the part itself: whatever
                    // else it held is missing, and its absence is named when it is looked for.
                    if replacing.is_some() {
                        continue;
                    }
                    return Err(Error::MissingSplit { path: first.clone(), part, count, expected });
                }
                let mapped = map_file(&expected)?;
                let index = u16::try_from(gguf.parts.len())
                    .map_err(|_| invalid(&first, "too many parts".into()))?;
                let parsed = parse(&mapped, index)?;
                if replaced(&parsed.tensors) {
                    continue;
                }
                gguf.parts.push(mapped);
                gguf.add_tensors(parsed.tensors)?;
            }
        }
        if let (Some(tensors), Some(r)) = (other, &replacing) {
            gguf.replace_tensors(&r.names, tensors);
        }
        gguf.replacing = replacing;
        Ok(gguf)
    }

    /// A model of which only the header is there: `header` is the start of a
    /// file of `bytes` bytes, whose data reads as zeros. The directory, the
    /// metadata and every size are those of the file, so that what a model
    /// would take can be planned before its file is there; the zeros take
    /// address space and no memory. Such a model must not be served
    /// ([`Gguf::is_hollow`]).
    pub fn hollow(header: &[u8], bytes: u64) -> Result<Self> {
        let path = PathBuf::from("(a model that is not there)");
        let io = |source| Error::Io { path: path.clone(), source };
        let len = usize::try_from(bytes).unwrap_or(usize::MAX).max(header.len());
        let mut map = MmapOptions::new().len(len).no_reserve_swap().map_anon().map_err(io)?;
        map[..header.len()].copy_from_slice(header);
        let map = map.make_read_only().map_err(io)?;
        let mut gguf = Self::of_first(Part { path: path.clone(), map })?;
        gguf.hollow = true;
        Ok(gguf)
    }

    /// Whether the model is a header without data ([`Gguf::hollow`]).
    pub fn is_hollow(&self) -> bool {
        self.hollow
    }

    /// The model of its first part.
    fn of_first(part: Part) -> Result<Self> {
        let parsed = parse(&part, 0)?;
        let mut gguf = Self {
            parts: Vec::new(),
            version: parsed.version,
            alignment: parsed.alignment,
            meta: Vec::new(),
            meta_index: HashMap::new(),
            tensors: Vec::new(),
            tensor_index: HashMap::new(),
            hollow: false,
            replacing: None,
        };
        for (i, entry) in parsed.meta.into_iter().enumerate() {
            if gguf.meta_index.insert(entry.key.clone(), i).is_some() {
                let what = format!("metadata key '{}' appears twice", entry.key);
                return Err(invalid(&part.path, what));
            }
            gguf.meta.push(entry);
        }
        gguf.parts.push(part);
        gguf.add_tensors(parsed.tensors)?;
        Ok(gguf)
    }

    fn add_tensors(&mut self, tensors: Vec<TensorInfo>) -> Result<()> {
        for tensor in tensors {
            let index = self.tensors.len();
            if self.tensor_index.insert(tensor.name.clone(), index).is_some() {
                let path = &self.parts[usize::from(tensor.part)].path;
                return Err(invalid(path, format!("tensor '{}' appears twice", tensor.name)));
            }
            self.tensors.push(tensor);
        }
        Ok(())
    }

    /// Leaves out the tensors of `names` and puts `tensors` in place of those of the same names,
    /// or after the last one.
    fn replace_tensors(&mut self, names: &[String], tensors: Vec<TensorInfo>) {
        let mut with: Vec<Option<TensorInfo>> = tensors.into_iter().map(Some).collect();
        let mut take = |name: &str| {
            with.iter_mut().find(|t| t.as_ref().is_some_and(|t| t.name == name))?.take()
        };
        let own = std::mem::take(&mut self.tensors);
        self.tensors.extend(own.into_iter().filter_map(|own| match take(&own.name) {
            None if names.contains(&own.name) => None,
            replaced => Some(replaced.unwrap_or(own)),
        }));
        self.tensors.extend(with.into_iter().flatten());
        self.tensor_index =
            self.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
    }

    /// The GGUF format version of the file.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The alignment of tensor data in the file, in bytes.
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The path of part `part` (0 for a single file).
    pub fn path(&self, part: u16) -> &Path {
        &self.parts[usize::from(part)].path
    }

    /// The number of files the model is stored in.
    pub fn n_parts(&self) -> usize {
        self.parts.len()
    }

    /// The total size of all parts in bytes.
    pub fn file_size(&self) -> u64 {
        self.parts.iter().map(|p| p.map.len() as u64).sum()
    }

    /// The metadata value stored under `key`.
    pub fn get(&self, key: &str) -> Option<Value<'_>> {
        let entry = &self.meta[*self.meta_index.get(key)?];
        self.decode_entry(entry)
    }

    fn decode_entry(&self, entry: &MetaEntry) -> Option<Value<'_>> {
        let bytes = &self.parts[0].map[entry.range.clone()];
        value::decode(entry.ty, bytes).map(|(value, _)| value)
    }

    /// All metadata in file order.
    pub fn metadata(&self) -> impl Iterator<Item = (&str, Value<'_>)> {
        self.meta.iter().filter_map(|e| Some((e.key.as_str(), self.decode_entry(e)?)))
    }

    /// All metadata in file order as the file stores it: the key, the type of the value and the
    /// bytes behind the number of that type.
    pub fn raw_metadata(&self) -> impl Iterator<Item = (&str, ValueType, &[u8])> {
        let map = &self.parts[0].map;
        self.meta.iter().map(|e| (e.key.as_str(), e.ty, &map[e.range.clone()]))
    }

    /// An integer value. Any integer type is accepted when the value is not
    /// negative.
    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    /// A float value (`f32` or `f64`).
    pub fn f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// A string value that is valid UTF-8.
    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub fn array(&self, key: &str) -> Option<Array<'_>> {
        self.get(key)?.as_array()
    }

    /// `general.architecture`, the key that selects the model implementation.
    pub fn architecture(&self) -> Option<&str> {
        self.str("general.architecture")
    }

    /// The tensor directory, in file order, first part first.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|i| &self.tensors[*i])
    }

    /// The data of a tensor of this model, as stored in the file.
    ///
    /// # Panics
    ///
    /// Panics when `tensor` does not come from this model's directory.
    pub fn data(&self, tensor: &TensorInfo) -> &[u8] {
        let map = &self.parts[usize::from(tensor.part)].map;
        &map[tensor.offset as usize..(tensor.offset + tensor.size) as usize]
    }
}

fn invalid(path: &Path, what: String) -> Error {
    Error::Invalid { path: path.to_owned(), what }
}

/// The file of a replacement mapped as part `index`, and its tensors. It may hold the tensors
/// of its names and no others.
fn open_replacement(replacing: &Replacing, index: u16) -> Result<(Part, Vec<TensorInfo>)> {
    let part = map_file(&replacing.path)?;
    let parsed = parse(&part, index)?;
    if let Some(stray) = parsed.tensors.iter().find(|t| !replacing.names.contains(&t.name)) {
        return Err(invalid(
            &replacing.path,
            format!(
                "holds the tensor '{}', and only {} may come from it",
                stray.name,
                replacing.names.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ")
            ),
        ));
    }
    if parsed.tensors.is_empty() {
        return Err(invalid(&replacing.path, "holds no tensor".into()));
    }
    Ok((part, parsed.tensors))
}

fn map_file(path: &Path) -> Result<Part> {
    let io = |source| Error::Io { path: path.to_owned(), source };
    let file = File::open(path).map_err(io)?;
    // SAFETY: the mapping is read-only and private to this process. The
    // contract of `Gguf::open` is that the file is not truncated or rewritten
    // while it is open; model files are written once and then only read.
    let map = unsafe { Mmap::map(&file) }.map_err(io)?;
    Ok(Part { path: path.to_owned(), map })
}

/// `prefix-00002-of-00005.gguf` taken apart.
struct SplitName {
    dir: PathBuf,
    prefix: String,
    part: u32,
    count: u32,
}

impl SplitName {
    fn path_of(&self, part: u32) -> PathBuf {
        self.dir.join(format!("{}-{:05}-of-{:05}.gguf", self.prefix, part, self.count))
    }
}

fn split_name(path: &Path) -> Option<SplitName> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (prefix, part) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(count) || !digits(part) {
        return None;
    }
    let (part, count) = (part.parse().ok()?, count.parse().ok()?);
    if part == 0 || part > count {
        return None;
    }
    Some(SplitName {
        dir: path.parent().unwrap_or(Path::new("")).to_owned(),
        prefix: prefix.to_owned(),
        part,
        count,
    })
}

struct Parsed {
    version: u32,
    alignment: u64,
    meta: Vec<MetaEntry>,
    tensors: Vec<TensorInfo>,
}

/// A bounds-checked reader over the mapped header.
struct Cursor<'a> {
    path: &'a Path,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|end| *end <= self.buf.len()).ok_or(
            Error::Truncated { path: self.path.to_owned(), what, offset: self.pos as u64 },
        )?;
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn u32(&mut self, what: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self, what: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8, what)?.try_into().expect("8 bytes")))
    }

    fn string(&mut self, what: &'static str) -> Result<&'a str> {
        let len = self.u64(what)?;
        let len = usize::try_from(len).unwrap_or(usize::MAX);
        let bytes = self.take(len, what)?;
        std::str::from_utf8(bytes)
            .map_err(|_| invalid(self.path, format!("{what} is not valid UTF-8")))
    }
}

fn parse(part: &Part, part_index: u16) -> Result<Parsed> {
    let path = part.path.as_path();
    let buf = &part.map[..];
    let mut cur = Cursor { path, buf, pos: 0 };

    if buf.len() < 4 || &buf[..4] != b"GGUF" {
        return Err(Error::NotGguf { path: path.to_owned() });
    }
    cur.pos = 4;
    let version = cur.u32("the header")?;
    if version != 3 {
        return Err(Error::Version { path: path.to_owned(), version });
    }
    let n_tensors = cur.u64("the header")?;
    let n_meta = cur.u64("the header")?;

    // Each entry takes at least 12 bytes (metadata) or 24 bytes (tensor), so
    // counts beyond the file size are refused before anything is reserved.
    let plausible = |count: u64, min_size: u64| count <= buf.len() as u64 / min_size;
    if !plausible(n_meta, 12) || !plausible(n_tensors, 24) {
        return Err(invalid(
            path,
            format!("header counts ({n_meta} metadata, {n_tensors} tensors) exceed the file size"),
        ));
    }

    let mut meta = Vec::with_capacity(n_meta as usize);
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_meta {
        let key = cur.string("a metadata key")?.to_owned();
        let type_id = cur.u32("a metadata value")?;
        let ty = ValueType::from_id(type_id).ok_or_else(|| {
            invalid(path, format!("metadata key '{key}' has unknown value type {type_id}"))
        })?;
        let (value, used) = value::decode(ty, &buf[cur.pos..]).ok_or(Error::Truncated {
            path: path.to_owned(),
            what: "a metadata value",
            offset: cur.pos as u64,
        })?;
        if key == "general.alignment" {
            alignment = value
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| invalid(path, "general.alignment is not a power of two".into()))?;
        }
        meta.push(MetaEntry { key, ty, range: cur.pos..cur.pos + used });
        cur.pos += used;
    }

    struct Raw {
        name: String,
        dims: Dims,
        type_id: u32,
        rel_offset: u64,
    }
    let mut raw = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = cur.string("a tensor name")?.to_owned();
        let n_dims = cur.u32("a tensor entry")? as usize;
        if n_dims > MAX_DIMS {
            return Err(invalid(path, format!("tensor '{name}' has {n_dims} dimensions")));
        }
        let mut dims = [0u64; MAX_DIMS];
        for dim in dims.iter_mut().take(n_dims) {
            *dim = cur.u64("a tensor entry")?;
        }
        let dims = Dims::new(&dims[..n_dims]).expect("at most MAX_DIMS");
        let type_id = cur.u32("a tensor entry")?;
        let rel_offset = cur.u64("a tensor entry")?;
        raw.push(Raw { name, dims, type_id, rel_offset });
    }

    let data_start = align_up(cur.pos as u64, alignment)
        .ok_or_else(|| invalid(path, "header size overflows".into()))?;

    let mut tensors = Vec::with_capacity(raw.len());
    for Raw { name, dims, type_id, rel_offset } in raw {
        let ty = GgmlType::from_id(type_id).ok_or_else(|| Error::UnknownTensorType {
            path: path.to_owned(),
            tensor: name.clone(),
            type_id,
        })?;
        // Quantized blocks never straddle rows: the innermost dimension must
        // hold a whole number of blocks.
        if !dims.get(0).is_multiple_of(u64::from(ty.block_values())) {
            return Err(invalid(
                path,
                format!(
                    "tensor '{name}': row length {} is not a multiple of the {ty} block of {} values",
                    dims.get(0),
                    ty.block_values()
                ),
            ));
        }
        let size = dims
            .n_values()
            .and_then(|n| ty.bytes_for(n))
            .ok_or_else(|| invalid(path, format!("tensor '{name}': size overflows")))?;
        if !rel_offset.is_multiple_of(alignment) {
            return Err(invalid(
                path,
                format!("tensor '{name}': offset {rel_offset} is not aligned to {alignment}"),
            ));
        }
        let offset = data_start
            .checked_add(rel_offset)
            .filter(|start| start.checked_add(size).is_some_and(|end| end <= buf.len() as u64))
            .ok_or(Error::Truncated {
                path: path.to_owned(),
                what: "tensor data",
                offset: buf.len() as u64,
            })?;
        tensors.push(TensorInfo { name, dims, ty, part: part_index, offset, size });
    }

    Ok(Parsed { version, alignment, meta, tensors })
}
